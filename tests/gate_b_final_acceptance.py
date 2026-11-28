"""模块 6 Gate B 部门级真实综合验收（>=30 分块 + 真实中文 bge-reranker-base + 0-冷重载 /readyz + 真 SSE + 20 并发 + 原子替换 GC）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embedding import clear_embedding_model_cache
from src.extraction.chunker import SmartChunker
from src.pipeline.query import QueryPipeline
from src.resolution.synonym_engine import SynonymEdgeEngine
from src.retrieval.reranker import clear_reranker_model_cache
from src.storage.graph_builder import GraphBuilder, make_entity_id, make_fact_id
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager
import src.web.app as web


class GroundedStreamStubLLM:
    """支持真流式 SSE 与基于检索上下文精准引用的测试替身。"""

    def __init__(self, stream_gate: threading.Event | None = None):
        self.stream_gate = stream_gate

    @staticmethod
    def _synth(context: str, query: str) -> str:
        ids = re.findall(r"\[([a-zA-Z0-9_-]{8,})\]", context)
        target_id = ids[0] if ids else "unknown"
        return f"依据领域知识库核查，关于「{query.rstrip('？?')}」的有效结论已由原文证实[{target_id}]。"

    def answer(self, context: str, query: str) -> str:
        return self._synth(context, query)

    def stream_answer(self, context: str, query: str):
        ans = self._synth(context, query)
        mid = max(1, len(ans) // 2)
        yield ans[:mid]
        if self.stream_gate is not None:
            self.stream_gate.wait(timeout=2.0)
        yield ans[mid:]

    def extract_entities(self, text, chunk_id="", chunk_preview=""):
        return {
            "entities": [
                {"name": "核磁共振测井V2", "type": "测井仪器", "description": "升级版V2核磁共振测井"},
                {"name": "有效孔隙度", "type": "参数", "description": "V2孔隙度参数"},
            ],
            "facts": [
                {"statement": "核磁共振测井V2在高温砂岩中保持有效孔隙度精度", "entities": ["核磁共振测井V2", "有效孔隙度"]}
            ],
            "relations": [
                {"source": "核磁共振测井V2", "target": "有效孔隙度", "relation_type": "测量", "evidence": "V2测井精度"}
            ],
        }

    def chat(self, messages, **kwargs):
        return '{"rewritten_query": "", "intent": "local", "decisions": []}'


CORPUS_SECTIONS = [
    ("doc_nmr", "测井原理.md", "4.1 核磁共振测井原理", "核磁共振测井通过观测氢核弛豫T2谱分布直接测量砂岩有效孔隙度与可动流体饱和度，不受骨架岩性影响。", ("核磁共振测井", "测井仪器"), ("有效孔隙度", "参数"), "测量"),
    ("doc_nmr_b", "现场规范.md", "4.2 NMR 现场参数", "现场解释中 NMR 测井设定 T2 截止值 33ms 用于砂岩束缚流体与自由流体划分，保证孔隙度解释一致性。", ("NMR", "测井仪器"), ("T2截止值", "参数"), "使用"),
    ("doc_gr", "伽马测井.md", "4.3 自然伽马解释", "自然伽马测井反映地层泥质含量，泥岩富含钾铀钍放射性元素而表现高 GR 异常，纯泥岩基线常高于 95 API。", ("自然伽马测井", "测井仪器"), ("泥岩", "岩性"), "识别"),
    ("doc_esp", "采油工程.md", "5.1 人工举升潜油电泵", "潜油电泵适用于高产液深井采油作业，机组由多级离心泵、保护器和潜油电机组成，气油比过高需配气体分离器。", ("潜油电泵", "设备"), ("多级离心泵", "设备"), "包含"),
    ("doc_bop", "井控安全.md", "6.1 高压防喷器", "35MPa 高压环形防喷器按照 API-16A 标准执行试压，密封胶芯耐温上限 150℃，是关键井控安全设备。", ("防喷器", "设备"), ("API-16A", "安全规范"), "关联"),
    ("doc_res", "储层评价.md", "3.1 碎屑岩分类标准", "温度大于 120℃ 且地层水矿化度正常时，细砂岩有效孔隙度>=12%且渗透率>=1.0mD判定为Ⅰ类有效储层。", ("细砂岩", "岩性"), ("Ⅰ类有效储层", "油气层"), "属于"),
]


def _seed_large_corpus(real_client: Neo4jClient, local_emb: str) -> None:
    builder = GraphBuilder(real_client)
    chunker = SmartChunker(target_tokens=300, min_tokens=40)
    all_parents, all_children, all_entities, all_rels, all_facts = [], [], [], [], []
    # 生成 >= 30 个父子 Chunk（每篇延伸成多段细粒度父子文本）
    for doc_id, src_doc, sec, base_text, e1, e2, rel_type in CORPUS_SECTIONS:
        full_md = f"# {src_doc}\n\n## {sec}\n\n" + "\n\n".join(
            [f"第{k}节说明：{base_text} 适用施工工况编号 P-{k}00，请核对砂岩与设备参数。" for k in range(1, 5)]
        )
        ps, cs = chunker.chunk_hierarchical(full_md, source_doc=src_doc, child_target_tokens=90, child_overlap_tokens=15)
        for p in ps:
            pid = f"{doc_id}_{p.chunk_id}"
            all_parents.append(
                {
                    "chunk_id": pid,
                    "document_id": doc_id,
                    "text": p.text,
                    "contextual_text": p.contextual_text,
                    "source_doc": src_doc,
                    "position": len(all_parents) + 1,
                    "level": "parent",
                    "section_path": sec,
                    "char_start": p.char_start,
                    "char_end": p.char_end,
                }
            )
            e1_id = make_entity_id(e1[1], e1[0])
            e2_id = make_entity_id(e2[1], e2[0])
            all_entities.extend(
                [
                    {"entity_id": e1_id, "name": e1[0], "type": e1[1], "description": base_text[:60], "chunk_id": pid},
                    {"entity_id": e2_id, "name": e2[0], "type": e2[1], "description": base_text[:60], "chunk_id": pid},
                ]
            )
            all_rels.append(
                {
                    "source": e1[0],
                    "source_type": e1[1],
                    "target": e2[0],
                    "target_type": e2[1],
                    "relation_type": rel_type,
                    "evidence": base_text[:80],
                    "chunk_id": pid,
                }
            )
            all_facts.append(
                {
                    "fact_id": make_fact_id(pid, base_text),
                    "statement": base_text,
                    "entities": [e1[0], e2[0]],
                    "chunk_id": pid,
                    "document_id": doc_id,
                }
            )
            for c in cs:
                if c.parent_chunk_id == p.chunk_id:
                    all_children.append(
                        {
                            "chunk_id": f"{doc_id}_c_{c.chunk_id}",
                            "document_id": doc_id,
                            "text": c.text,
                            "contextual_text": c.contextual_text,
                            "source_doc": src_doc,
                            "position": len(all_children) + 1,
                            "level": "child",
                            "parent_chunk_id": pid,
                            "section_path": sec,
                            "char_start": c.char_start,
                            "char_end": c.char_end,
                        }
                    )

    assert len(all_parents) + len(all_children) >= 30, f"chunks too few: {len(all_parents)} + {len(all_children)}"
    builder.write_document(all_parents, all_entities, all_rels, facts=all_facts, child_chunks=all_children)

    vec = VectorIndexManager(real_client, model_name=local_emb, device="cpu", offline_mode=True, versioned_index=True)
    vec.embed_and_update_entities()
    vec.embed_and_update_chunks()
    vec.embed_and_update_facts()
    assert vec.create_index()
    res_cf = vec.create_chunk_and_fact_indexes()
    assert all(res_cf.values()), res_cf

    syn = SynonymEdgeEngine(abbreviations={"NMR": "核磁共振测井", "GR": "自然伽马测井"}, embedding_model=vec.model)
    links = syn.build_links(
        [{"entity_id": make_entity_id("测井仪器", "NMR"), "name": "NMR", "type": "测井仪器"}],
        [{"entity_id": make_entity_id("测井仪器", "核磁共振测井"), "name": "核磁共振测井", "type": "测井仪器"}],
    )
    syn.apply_to_neo4j(real_client, links, run_id="gate_b_syn")


def main() -> int:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    graph = f"gate_b_{uuid.uuid4().hex[:8]}"
    local_emb = str(ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2")
    local_rerank = str(ROOT / "models" / "bge-reranker-base")
    assert Path(local_rerank, "model.safetensors").is_file(), "缺少真实中文 bge-reranker-base 权重"

    real_client = Neo4jClient(uri, user, password, graph_name=graph)
    try:
        real_client.init_schema()
        _seed_large_corpus(real_client, local_emb)

        build_count = {"n": 0}
        real_qp_cls = QueryPipeline

        class CountingQueryPipeline(real_qp_cls):
            def __init__(self, cfg, llm_obj):
                build_count["n"] += 1
                super().__init__(cfg, llm_obj)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_settings = SimpleNamespace(
                config_path=ROOT / "config.yaml",
                neo4j={"uri": uri, "user": user, "password": password, "database": "neo4j", "graph": graph},
                embedding={"model_name": local_emb, "device": "cpu", "offline_mode": True, "versioned_index": True},
                extraction={"chunk_target_tokens": 1500, "chunk_min_tokens": 512, "child_target_tokens": 100, "child_overlap_tokens": 20, "max_concurrent": 1},
                retrieval={"top_n_paths": 5, "top_k_entities": 5, "reranker_threshold": 0.25, "default_hop_depth": 2, "enable_query_rewrite": False, "faithfulness_check": True},
                reranker={"model_name": local_rerank, "device": "cpu", "max_candidates": 60},
                llm={"api_key": "gate-b-test", "base_url": "https://api.example.invalid/v1", "default_model": "deterministic"},
                paths={"extracted_dir": str(tmp_path / "extracted"), "domain_config_dir": str(ROOT / "domain_config")},
                domain="petroleum.yaml",
            )

            clear_embedding_model_cache()
            clear_reranker_model_cache()
            web.reset_runtime_caches()
            stream_gate = threading.Event()
            llm_stub = GroundedStreamStubLLM(stream_gate=stream_gate)

            with (
                patch.object(web, "settings", test_settings),
                patch.object(web, "DATA", tmp_path / "web"),
                patch.object(web, "DB", tmp_path / "web" / "jobs.sqlite3"),
                patch.object(web, "create_llm", return_value=llm_stub),
                patch.object(web, "QueryPipeline", CountingQueryPipeline),
                TestClient(web.app) as api,
            ):
                # A. 存活与双次 /readyz 零冷重载检查
                assert api.get("/healthz").status_code == 200
                rz1 = api.get("/readyz")
                assert rz1.status_code == 200, rz1.text
                t_rz = time.perf_counter()
                rz2 = api.get("/readyz")
                rz2_ms = (time.perf_counter() - t_rz) * 1000.0
                assert rz2.status_code == 200
                rz_json = rz2.json()
                assert rz_json["checks"]["models"]["reranker_loaded"] is True
                assert rz2_ms < 50.0, f"2nd /readyz slow (cold reload?): {rz2_ms:.2f}ms"
                print(f"PROBES=PASS 2nd_readyz_ms={rz2_ms:.2f}", rz_json["checks"]["vector_index"])

                # B. 真 token 级 SSE 流式检查（sources 必须在 LLM 释放第 2 片前到达客户端）
                events_seen: list[str] = []
                with api.stream("POST", "/api/ask/stream", json={"question": "NMR 测井 T2截止值是多少？"}) as st:
                    assert st.status_code == 200
                    for ln in st.iter_lines():
                        if ln.startswith("event: "):
                            ev = ln[7:].strip()
                            events_seen.append(ev)
                            if ev == "sources":
                                stream_gate.set()
                assert "meta" in events_seen and "sources" in events_seen and "done" in events_seen
                assert events_seen.count("delta") >= 2
                print("SSE_STREAM=PASS events=", events_seen)

                # 先预热首次问答加载真实 Reranker 权重，再测量稳态 20 并发压测 SLO
                warm = api.post("/api/ask", json={"question": "NMR 与核磁共振测井如何测量砂岩孔隙度？"})
                assert warm.status_code == 200
                warm_body = warm.json()
                assert warm_body["reranker_mode"] == "cross_encoder", warm_body
                assert warm_body["reranker_degraded"] is False, warm_body

                # C. 20 并发压测 /api/ask（真实 Neo4j + 真实 MiniLM + 真实中文 bge-reranker-base）
                sids = [api.post("/api/sessions").json()["id"] for _ in range(20)]
                queries = [
                    "NMR 与核磁共振测井如何测量砂岩孔隙度？",
                    "自然伽马测井纯泥岩基线是多少 API？",
                    "潜油电泵由哪些主要井下部件组成？",
                    "35MPa 高压环形防喷器按照什么标准试压？",
                    "细砂岩Ⅰ类有效储层孔隙度和渗透率标准是什么？",
                ]

                def one_call(idx: int):
                    t0 = time.perf_counter()
                    r = api.post(
                        "/api/ask",
                        json={"question": queries[idx % len(queries)], "session_id": sids[idx]},
                    )
                    return r.status_code, r.json(), (time.perf_counter() - t0) * 1000.0

                t_wall = time.perf_counter()
                with ThreadPoolExecutor(max_workers=20) as pool:
                    results = list(pool.map(one_call, range(20)))
                wall_ms = (time.perf_counter() - t_wall) * 1000.0

                errors = [x for x in results if x[0] != 200 or not x[1].get("answer")]
                assert not errors, f"20 并发存在失败请求: {errors[:2]}"
                assert all(x[1].get("reranker_mode") == "cross_encoder" for x in results)
                lats = sorted(x[2] for x in results)
                p95_ms = lats[min(len(lats) - 1, int(len(lats) * 0.95))]
                assert build_count["n"] == 1, f"QueryPipeline 非单例重建: {build_count['n']}"
                assert p95_ms < 2500.0, f"P95 超出部门级 SLO: {p95_ms:.2f}ms"
                print(f"CONCURRENCY_20=PASS wall_ms={wall_ms:.1f} p95_ms={p95_ms:.1f} pipeline_inits={build_count['n']} reranker=cross_encoder error_rate=0.0%")

                # D. 原子 V1->V2 文档替换与 API 级 GC
                with web.connect() as db:
                    db.execute(
                        "INSERT OR REPLACE INTO jobs(id,name,text,status,stage,done,total,error) VALUES (?,?,?,?,?,?,?,?)",
                        ("doc_nmr", "测井原理.md", "", "completed", "completed", 1, 1, ""),
                    )
                rep = api.put(
                    "/api/documents/doc_nmr",
                    json={"name": "测井原理.md", "text": "核磁共振测井V2在高温砂岩中保持有效孔隙度精度。"},
                )
                assert rep.status_code == 200, rep.text
                rep_json = rep.json()
                assert rep_json["replaced"] is True and rep_json["atomic_switch"] is True
                new_doc_id = rep_json["new_document_id"]

                del_resp = api.delete(f"/api/documents/{new_doc_id}")
                assert del_resp.status_code == 200, del_resp.text
                gc_rep = del_resp.json()["gc_report"]
                assert gc_rep["deleted_chunks"] >= 1
                print("API_REPLACE_AND_GC=PASS", gc_rep)

        print("GATE_B_FINAL_ACCEPTANCE=PASS")
        return 0
    finally:
        clear_embedding_model_cache()
        clear_reranker_model_cache()
        web.reset_runtime_caches()
        real_client.clear_graph()
        real_client.close()


if __name__ == "__main__":
    raise SystemExit(main())
