"""运行真实 examples ingestion/query 验收并输出可审计 JSON。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import create_llm
from src.config.settings import Settings
from src.pipeline.ingestion import IngestionPipeline
from src.pipeline.query import QueryPipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", default="examples/工程知识示例.md")
    parser.add_argument("--output", required=True)
    parser.add_argument("--offline-fixture", action="store_true")
    args = parser.parse_args()
    settings = Settings.load(args.config)
    text = Path(args.input).read_text(encoding="utf-8")
    source = Path(args.input).name
    result = {"input": args.input, "config": args.config, "source": source, "stages": {}}

    class FixtureLLM:
        def extract_entities(self, prompt, chunk_id="", chunk_preview=""):
            entities = []
            for name, entity_type in (("砂岩", "岩石"), ("储层", "地质对象"), ("储集能力", "能力"), ("孔隙度", "物性"), ("渗透率", "物性"), ("测井资料", "资料"), ("岩性", "地质属性"), ("物性", "地质属性")):
                if name in prompt:
                    entities.append({"name": name, "type": entity_type, "description": "示例文档中的工程概念"})
            relations = []
            if "砂岩" in prompt and "储层" in prompt:
                relations.append({"source": "砂岩", "target": "储层", "relation_type": "属于", "evidence": "砂岩可作为储层岩石"})
            if "孔隙度" in prompt and "储集能力" in prompt:
                relations.append({"source": "孔隙度", "target": "储集能力", "relation_type": "影响", "evidence": "孔隙度影响储层的储集能力"})
            return {"entities": entities, "relations": relations}

        def answer(self, context, query):
            match = re.search(r"\[([^\]]+)\]", context)
            citation = f"[{match.group(1)}]" if match else ""
            return f"离线验收夹具回答：依据示例文档可回答该问题。{citation}"

    llm = FixtureLLM() if args.offline_fixture else create_llm(settings)
    started = time.perf_counter()
    ingestion = IngestionPipeline(settings, llm)
    try:
        ingest_result = ingestion.run_from_texts([text], source_doc=source, skip_resolution=True)[0]
        result["stages"]["ingestion"] = {
            "status": "ok",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "result": ingest_result,
        }
    except Exception as exc:
        result["stages"]["ingestion"] = {
            "status": "failed",
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1

    pipeline = QueryPipeline(settings, llm)
    try:
        client = pipeline.client
        graph = client.graph_name
        node_count = client.run(
            "MATCH (n) WHERE n.graph = $graph RETURN count(n) AS nodes",
            {"graph": graph},
        )[0]["nodes"]
        edge_count = client.run(
            "MATCH (a)-[r]->(b) WHERE a.graph = $graph AND b.graph = $graph "
            "RETURN count(r) AS outgoing_edges",
            {"graph": graph},
        )[0]["outgoing_edges"]
        result["graph"] = {"graph": graph, "nodes": node_count, "outgoing_edges": edge_count}
        index_info = pipeline.vector_index.get_index_info()
        result["vector_index"] = {
            "state": index_info.get("state") if index_info else None,
            "dimension": pipeline.vector_index._index_dimension(index_info.get("options")) if index_info else None,
        }
        questions = ["砂岩可以作为哪类岩石？", "孔隙度会影响什么？", "测井资料可以帮助识别什么？"]
        query_results = []
        for question in questions:
            query_started = time.perf_counter()
            answer = pipeline.ask(question)
            elapsed = round(time.perf_counter() - query_started, 3)
            source_ids = {source["chunk_id"] for source in answer.get("sources", [])}
            cited_ids = set(re.findall(r"\[([^\]]+)\]", answer.get("answer", "")))
            query_results.append({
                "question": question,
                "elapsed_seconds": elapsed,
                "retrieval_status": answer.get("retrieval_status"),
                "retrieval_mode": answer.get("retrieval_mode"),
                "reranker_mode": answer.get("reranker_mode"),
                "source_count": len(source_ids),
                "cited_ids": sorted(cited_ids),
                "citation_ids_are_known": cited_ids.issubset(source_ids),
                "answer": answer.get("answer", ""),
            })
        result["queries"] = query_results
    except Exception as exc:
        result["query"] = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1
    finally:
        pipeline.close()

    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
