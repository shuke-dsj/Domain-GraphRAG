"""批次 2 严格契约验收测试（对应 P1-03, G-03 ~ G-10, G-12, G-13）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.config.settings import Settings
from src.errors import ErrorCode, InputError, LLMError
from src.extraction.boundary_defender import BoundaryDefender
from src.extraction.chunker import SmartChunker
from src.extraction.llm_extractor import SchemaConstrainedExtractor
from src.llm.deepseek import DeepSeekAdapter
from src.pipeline.ingestion import IngestionPipeline
from src.pipeline.query import QueryPipeline
from src.resolution.synonym_engine import SynonymEdgeEngine
from src.retrieval.atomic_tools import AtomicTools
from src.retrieval.hybrid_search import HybridSearchEngine, get_graph_version
from src.retrieval.reranker import Reranker
from src.storage.graph_builder import GraphBuilder, make_entity_id
from src.storage.lifecycle import DocumentLifecycleManager
from src.storage.neo4j_client import Neo4jClient
from src.utils.pdf_ocr_extract import _reconstruct_page_text_with_tables, process_pdf
import src.web.app as web

ROOT = Path(__file__).resolve().parents[1]


class Batch2RemediationTests(unittest.TestCase):
    def test_p1_03_html_aligned_tables_and_ocr_table_reconstruction_and_encrypted_pdf(self):
        chunker = SmartChunker(target_tokens=65, min_tokens=20)
        html_tbl = (
            "<table>"
            "<tr><th>储层级别</th><th>孔隙度范围</th><th>渗透率</th></tr>"
            + "".join(
                f"<tr><td>级别{i}砂岩有效储层</td><td>{8+i}%~{12+i}%</td><td>{i}.5mD</td></tr>"
                for i in range(1, 9)
            )
            + "</table>"
        )
        aligned_tbl = "\n".join(
            [
                "参数代码    测量含义    适用岩性",
                "GR          自然伽马    砂岩与泥岩",
                "NMR         核磁共振    有效储层孔隙",
                "AC          声波时差    碎屑岩地层",
                "SP          自然电位    渗透性地层",
                "DEN         密度测井    骨架孔隙度",
            ]
        )
        html_chunks = chunker.chunk(html_tbl, source_doc="t_html.md")
        self.assertGreater(len(html_chunks), 1)
        for ch in html_chunks:
            self.assertTrue(ch.contains_table)
            self.assertIn("储层级别", ch.text)

        aligned_chunks = chunker.chunk(aligned_tbl, source_doc="t_aligned.txt")
        self.assertGreater(len(aligned_chunks), 1)
        for ch in aligned_chunks:
            self.assertTrue(ch.contains_table)
            self.assertIn("参数代码", ch.text)

        ocr_data = {
            "text": ["岩性", "孔隙度", "渗透率", "细砂岩", "15%", "2.5mD", "泥岩", "3%", "0.01mD"],
            "left": [20, 150, 290, 20, 150, 290, 20, 150, 290],
            "top": [10, 10, 10, 40, 40, 40, 70, 70, 70],
            "width": [40, 50, 50, 50, 30, 50, 40, 25, 60],
            "height": [14] * 9,
        }
        md_page = _reconstruct_page_text_with_tables(ocr_data)
        self.assertIn("| 岩性 | 孔隙度 | 渗透率 |", md_page)
        self.assertIn("| --- | --- | --- |", md_page)
        self.assertIn("| 细砂岩 | 15% | 2.5mD |", md_page)

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "enc.pdf"
            pdf.write_bytes(b"%PDF-1.4\n%fake\n")
            fake_fitz = SimpleNamespace(open=lambda p: SimpleNamespace(is_encrypted=True, page_count=1, close=lambda: None))
            fake_tess = SimpleNamespace(pytesseract=SimpleNamespace(tesseract_cmd=""))
            with patch.dict(sys.modules, {"fitz": fake_fitz, "pytesseract": fake_tess}):
                with self.assertRaises(InputError):
                    process_pdf(pdf, Path(tmp) / "out", 150, "eng", None, False)

    def test_g03_true_streaming_sse_yields_sources_before_llm_finishes(self):
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"NMR测井"}}]}'.encode("utf-8"),
            'data: {"choices":[{"delta":{"content":"使用T2截止值33ms[c1]。"}}], "usage":{"total_tokens":42}}'.encode("utf-8"),
            b"data: [DONE]",
        ]
        mock_resp = MagicMock(status_code=200)
        mock_resp.iter_lines.return_value = iter(sse_lines)
        adapter = DeepSeekAdapter(api_key="k", base_url="https://api.example.invalid/v1", default_model="m1")
        with patch("src.llm.deepseek.requests.post", return_value=mock_resp):
            tokens = list(adapter.stream_answer("ctx", "q"))
        self.assertEqual(tokens, ["NMR测井", "使用T2截止值33ms[c1]。"])
        self.assertEqual(adapter.last_usage.get("total_tokens"), 42)

        # 验证 /api/ask/stream 先推 meta & sources，之后 LLM 流才逐个放出 token
        first_chunk_gate = threading.Event()
        source_arrived_before_llm = {"ok": False}

        class StreamingQP:
            def stream_ask(self, q, conversation_context="", intent="local"):
                yield ("sources", {"paths": [{"entry_entity": "NMR"}], "sources": [{"chunk_id": "c1", "text": "T2截止值33ms"}], "retrieval_mode": "hipporag2_ppr", "reranker_mode": "cross_encoder"})
                first_chunk_gate.wait(timeout=2.0)
                yield ("delta", {"text": "NMR设定T2截止值"})
                yield ("delta", {"text": "33ms[c1]。"})
                yield ("done", {"answer": "NMR设定T2截止值33ms[c1]。", "retrieval_status": "ok", "claims": [{"supported": True, "faithful": True}], "metrics": {"total_ms": 12.0}})

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            web.reset_runtime_caches()
            test_settings = SimpleNamespace(
                config_path=ROOT / "config.yaml",
                neo4j={"uri": "bolt://localhost:7687", "graph": "g"},
                embedding={"model_name": "m"},
                extraction={},
                retrieval={"enable_query_rewrite": False},
                reranker={"model_name": "r"},
                llm={"api_key": "k", "base_url": "https://x.invalid/v1", "default_model": "m"},
                paths={"extracted_dir": str(tp / "ext")},
                domain="general.yaml",
            )
            try:
                with (
                    patch.object(web, "settings", test_settings),
                    patch.object(web, "DATA", tp / "web"),
                    patch.object(web, "DB", tp / "web" / "jobs.sqlite3"),
                    patch.object(web, "get_query_pipeline", return_value=StreamingQP()),
                    TestClient(web.app) as api,
                ):
                    sid = api.post("/api/sessions").json()["id"]
                    with api.stream("POST", "/api/ask/stream", json={"question": "NMR T2截止值?", "session_id": sid}) as resp:
                        self.assertEqual(resp.status_code, 200)
                        events = []
                        for ln in resp.iter_lines():
                            if ln.startswith("event: "):
                                ev = ln[7:].strip()
                                events.append(ev)
                                if ev == "sources":
                                    source_arrived_before_llm["ok"] = True
                                    first_chunk_gate.set()
                        self.assertTrue(source_arrived_before_llm["ok"])
                        self.assertEqual(events[:4], ["meta", "sources", "delta", "delta"])
                        self.assertEqual(events[-1], "done")
            finally:
                web.reset_runtime_caches()

    def test_g04_atomic_replace_preserves_v1_on_failure_and_rollback_bumps_version(self):
        exec_calls = []
        fake_client = SimpleNamespace(
            graph_name="g_atomic",
            run=lambda cypher, params=None: [{"max_ver": 1}] if "max(c.doc_version)" in cypher else [],
            execute_write_batch=lambda stmts: exec_calls.extend(stmts),
        )
        mgr = DocumentLifecycleManager(fake_client)

        # 验证 V2 失败时不触发任何 V1 删除/修改事务
        class StagedFailPipeline:
            def run_from_texts(self, texts, source_doc="", skip_resolution=False, progress=None, document_id=None, doc_version=1, is_active=True):
                raise RuntimeError("V2 embedding crash")

        with self.assertRaises(RuntimeError):
            mgr.replace_document(StagedFailPipeline(), "doc_v1", "new v2 text", "spec.md")
        self.assertEqual(exec_calls, [])

        class StagedOkPipeline:
            seen_args = {}
            def run_from_texts(self, texts, source_doc="", skip_resolution=False, progress=None, document_id=None, doc_version=1, is_active=True):
                StagedOkPipeline.seen_args = {"doc_version": doc_version, "is_active": is_active}
                return [{"document_id": "doc_v2", "chunks": 1}]

        res = mgr.replace_document(StagedOkPipeline(), "doc_v1", "new v2 text", "spec.md", new_document_id="doc_v2")
        self.assertEqual(StagedOkPipeline.seen_args, {"doc_version": 2, "is_active": False})
        self.assertTrue(res["atomic_switch"])
        self.assertTrue(any("SET c.is_active = false" in s[0] for s in exec_calls))
        self.assertTrue(any("SET c.is_active = true" in s[0] for s in exec_calls))

        # rollback_run 必须递增图谱版本使快照即刻失效
        before_v = get_graph_version("g_rb")
        rb_client = SimpleNamespace(graph_name="g_rb", run=lambda *a, **k: [{"deleted": 2}])
        deleted = SynonymEdgeEngine.rollback_run(rb_client, "run_123")
        self.assertEqual(deleted, 2)
        self.assertEqual(get_graph_version("g_rb"), before_v + 1)

    def test_g05_homonym_type_binding_and_shortest_path_graph_isolation(self):
        captured = []
        fake_client = SimpleNamespace(
            graph_name="g_eid",
            run=lambda *a, **k: [],
            execute_write_batch=lambda stmts: captured.extend(stmts),
        )
        builder = GraphBuilder(fake_client)
        id_rock = make_entity_id("岩石", "砂岩")
        id_res = make_entity_id("油气层", "砂岩")
        builder.write_document(
            [{"chunk_id": "c1", "document_id": "d1", "text": "砂岩是储层也是岩石", "position": 1}],
            [
                {"entity_id": id_rock, "name": "砂岩", "type": "岩石", "description": "碎屑岩", "chunk_id": "c1"},
                {"entity_id": id_res, "name": "砂岩", "type": "油气层", "description": "储油层", "chunk_id": "c1"},
                {"name": "有效孔隙度", "type": "参数", "description": "孔隙占比", "chunk_id": "c1"},
            ],
            [
                {"source": "砂岩", "source_type": "油气层", "target": "有效孔隙度", "target_type": "参数", "relation_type": "包含", "chunk_id": "c1"}
            ],
        )
        rel_stmt = next(s for s in captured if "MERGE (src)-[r:RELATES" in s[0])
        self.assertEqual(rel_stmt[1]["batch"][0]["source_entity_id"], id_res)

        seen_cypher = []
        tools = AtomicTools(SimpleNamespace(graph_name="iso_g", run=lambda c, p=None: seen_cypher.append(c) or []))
        tools.find_shortest_path("A", "B", max_depth=3)
        self.assertIn("all(n IN nodes(path) WHERE n.graph = $graph)", seen_cypher[0])

    def test_g07_g08_global_routing_wide_pool_threshold_and_faithfulness(self):
        qp = QueryPipeline.__new__(QueryPipeline)
        qp.settings = SimpleNamespace(retrieval={"top_n_paths": 2, "reranker_threshold": 0.25, "faithfulness_check": True})
        qp.vector_index = SimpleNamespace(
            get_all_index_infos=lambda: {
                "entity": {"state": "ONLINE", "options": {"vector.dimensions": 384}},
                "chunk": {"state": "ONLINE", "options": {"vector.dimensions": 384}},
                "fact": {"state": "ONLINE", "options": {"vector.dimensions": 384}},
            },
            _dim=384,
            _index_dimension=lambda o: o.get("vector.dimensions"),
        )
        seen_top_k = {}

        def fake_search(q, *, top_k=10, intent="local", **kw):
            seen_top_k[intent] = top_k
            return [
                {"path_text": "d1_p1", "evidence_ids": [["c1"]], "vector_score": 0.9},
                {"path_text": "d1_p2", "evidence_ids": [["c2"]], "vector_score": 0.85},
                {"path_text": "d2_p1", "evidence_ids": [["c3"]], "vector_score": 0.8},
            ]

        qp.hybrid_search = SimpleNamespace(search=fake_search, last_mode="hipporag2_ppr")
        qp.reranker = Reranker()
        qp.reranker._model = SimpleNamespace(predict=lambda pairs, **kw: [0.95, 0.90, 0.85])
        qp.client = SimpleNamespace(
            graph_name="g",
            run=lambda cy, p=None: [
                {"chunk_id": "c1", "source_doc": "doc1.md", "text": "NMR T2截止值33ms", "position": 1},
                {"chunk_id": "c2", "source_doc": "doc1.md", "text": "砂岩孔隙度12%", "position": 2},
                {"chunk_id": "c3", "source_doc": "doc2.md", "text": "ESP 潜油电泵适用深井", "position": 1},
            ],
        )
        qp.llm = SimpleNamespace(answer=lambda ctx, q: "doc1与doc2对比显示T2截止值为33ms[c1]，ESP适用深井[c3]。")
        global_res = qp.ask("对比全部文档要点", intent="global")
        self.assertGreaterEqual(seen_top_k["global"], 40)
        self.assertEqual({s["source_doc"] for s in global_res["sources"]}, {"doc1.md", "doc2.md"})

        # 带合法 [c1] 但篡改数值为 99ms -> 必须被 _verify_faithfulness 拦截！
        qp.llm = SimpleNamespace(answer=lambda ctx, q: "NMR 测井 T2截止值为 99ms[c1]。")
        hallucinated = qp.ask("T2截止值多少", intent="local")
        self.assertEqual(hallucinated["retrieval_status"], "faithfulness_failed")
        self.assertEqual(hallucinated["error_code"], ErrorCode.CITATION_MISSING.value)

        # 低相关性分数低于 calibrated reranker_threshold=0.25 -> 触发 RETRIEVAL_FILTERED
        qp.reranker._model = SimpleNamespace(predict=lambda pairs, **kw: [0.05, 0.03, 0.01])
        abstained = qp.ask("今日股票大盘走势如何？", intent="local")
        self.assertEqual(abstained["error_code"], ErrorCode.RETRIEVAL_FILTERED.value)

    def test_g06_g09_g10_extractor_repair_edc_ingestion_manifest_and_decide_pair_context(self):
        # G-09: EDC canonicalize + LLM_SCHEMA_ERROR 1 次修复重试
        calls = {"n": 0}
        prompts = []

        class RepairLLM:
            def extract_entities(self, prompt, **kw):
                calls["n"] += 1
                prompts.append(prompt)
                if calls["n"] == 1:
                    return {"bad": "shape"}
                return {
                    "entities": [{"name": "细砂岩", "type": "岩石类型", "description": "碎屑岩"}],
                    "facts": [{"statement": "细砂岩孔隙度14%", "entities": ["细砂岩"]}],
                    "relations": [],
                }

        extractor = SchemaConstrainedExtractor(
            RepairLLM(),
            BoundaryDefender(["细砂岩"]),
            entity_types=["岩性", "参数"],
            mandatory_relations=["属于"],
            use_boundary_markers=True,
        )
        ext_res = extractor.extract("细砂岩孔隙度14%", chunk_id="chk1")
        self.assertEqual(calls["n"], 2)
        self.assertIn("Schema 校验失败", prompts[1])
        self.assertEqual(ext_res.entities[0].canonical_type, "岩性")

        class AlwaysBadLLM:
            def extract_entities(self, prompt, **kw):
                return {"broken": True}

        with self.assertRaises(LLMError) as err_ctx:
            SchemaConstrainedExtractor(AlwaysBadLLM(), BoundaryDefender([]), [], []).extract("text", "c")
        self.assertEqual(err_ctx.exception.error_code, ErrorCode.LLM_SCHEMA_ERROR)

        # G-06 + G-10: IngestionPipeline 偏移分块ID、Manifest 2.0 新字段、validating、decide_pair 注入证据与邻域
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            dom_dir = tp / "domain_config"
            dom_dir.mkdir()
            (dom_dir / "test.yaml").write_text(
                "domain:\n  name: t\nterminology: ['核磁共振测井', 'NMR']\nentity_types: ['测井仪器', '参数']\nrelation_types:\n  mandatory: ['测量']\n  allow_free: false\ndisambiguation:\n  auto_vector_threshold: 0.90\n  review_vector_threshold: 0.60\n  lexical_threshold: 0.30\n  polysemy_sim_threshold: 0.55\n",
                encoding="utf-8",
            )
            test_settings = SimpleNamespace(
                config_path=ROOT / "config.yaml",
                neo4j={"uri": "bolt://localhost:7687", "user": "neo4j", "password": "pw", "database": "neo4j", "graph": "g"},
                embedding={"model_name": str(ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2"), "device": "cpu", "offline_mode": True, "versioned_index": True},
                extraction={"chunk_target_tokens": 500, "chunk_min_tokens": 100, "child_target_tokens": 100, "child_overlap_tokens": 20, "max_concurrent": 1},
                reranker={"model_name": "models/bge-reranker-base"},
                paths={"extracted_dir": str(tp / "ext"), "domain_config_dir": str(dom_dir)},
                domain="test.yaml",
            )
            seen_stages = []
            seen_decide_prompts = []

            class MockPipeLLM:
                def extract_entities(self, prompt, **kw):
                    seen_decide_prompts.append(prompt)
                    return {
                        "entities": [
                            {"name": "核磁共振测井", "type": "测井仪器", "description": "测量T2"},
                            {"name": "T2截止值", "type": "参数", "description": "流体门限"},
                        ],
                        "facts": [{"statement": "核磁共振测井利用T2截止值评价砂岩孔隙度", "entities": ["核磁共振测井", "T2截止值"]}],
                        "relations": [{"source": "核磁共振测井", "target": "T2截止值", "relation_type": "测量"}],
                    }

                def chat(self, messages, **kw):
                    seen_decide_prompts.append(messages[0]["content"])
                    return '{"decision": "abstain", "confidence": 0.5, "reason": "test"}'

            fake_neo = SimpleNamespace(
                graph_name="g",
                init_schema=lambda: None,
                run=lambda cy, p=None: [],
                execute_write=lambda *a, **k: None,
                execute_write_batch=lambda *a, **k: None,
                close=lambda: None,
            )
            with (
                patch("src.pipeline.ingestion.Neo4jClient", return_value=fake_neo),
                patch("src.pipeline.ingestion.VectorIndexManager") as mock_vm_cls,
            ):
                vm_inst = mock_vm_cls.return_value
                vm_inst.create_index.return_value = True
                vm_inst.create_chunk_and_fact_indexes.return_value = {"chunk": True, "fact": True}
                vm_inst._dim = 384
                vm_inst.model = None
                pipe = IngestionPipeline(test_settings, MockPipeLLM())
                res = pipe.run_from_texts(
                    ["核磁共振测井在砂岩解释中使用T2截止值。"],
                    source_doc="nmr.md",
                    progress=lambda st, d, t: seen_stages.append(st),
                    skip_resolution=False,
                )
            doc_id = res[0]["document_id"]
            manifest = json.loads((tp / "ext" / "documents" / doc_id / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["tenant_id"], "default")
            self.assertEqual(manifest["doc_version"], 1)
            self.assertEqual(manifest["reranker_model"], "models/bge-reranker-base")
            self.assertIn("validating", seen_stages)
            # AC 自动机已激活并用【】包裹术语
            self.assertTrue(any("【核磁共振测井】" in p for p in seen_decide_prompts))

            # 直接检验 SynonymEdgeEngine 将 evidence_by_eid & neighbors_by_eid 传入 decide_pair Prompt
            cap_llm = SimpleNamespace(chat=lambda msgs, **kw: seen_decide_prompts.append(msgs[0]["content"]) or '{"decision":"abstain","confidence":0.5,"reason":"ok"}')
            from src.resolution.llm_disambiguator import LLMDisambiguator

            eng = SynonymEdgeEngine(lexical_threshold=0.05, review_vector_threshold=0.0, llm_disambiguator=LLMDisambiguator(cap_llm))
            e1 = make_entity_id("参数", "孔隙度A")
            e2 = make_entity_id("参数", "孔隙度B")
            eng.build_links(
                [{"entity_id": e1, "name": "孔隙度A", "type": "参数"}, {"entity_id": e2, "name": "孔隙度B", "type": "参数"}],
                evidence_by_eid={e1: "原文实证证据片段AAA", e2: "原文实证证据片段BBB"},
                neighbors_by_eid={e1: ["砂岩邻域X"], e2: ["泥岩邻域Y"]},
            )
            self.assertIn("原文实证证据片段AAA", seen_decide_prompts[-1])
            self.assertIn("砂岩邻域X", seen_decide_prompts[-1])

    def test_g12_and_g13_fulltext_init_path_anchoring_and_batch_manifest(self):
        ran_cyphers = []
        fake_drv = MagicMock()
        mock_client = Neo4jClient.__new__(Neo4jClient)
        mock_client.graph_name = "g_ft"
        mock_client._driver = fake_drv
        mock_client.migrate_entity_ids = lambda: None
        mock_client.run = lambda cy, p=None: ran_cyphers.append(cy) or []
        mock_client.init_schema()
        self.assertTrue(any("CREATE FULLTEXT INDEX chunk_text_fulltext" in c for c in ran_cyphers))
        self.assertTrue(any("CREATE FULLTEXT INDEX fact_text_fulltext" in c for c in ran_cyphers))

        # G-13: 从其他目录加载 config.yaml 仍能正确将相对路径锚定到 PROJECT_ROOT
        with tempfile.TemporaryDirectory() as cwd_tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"from src.config.settings import Settings; s=Settings('{ROOT.as_posix()}/config.yaml'); print(s.paths['extracted_dir'])",
                ],
                cwd=cwd_tmp,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(Path(proc.stdout.strip()).resolve(), (ROOT / "extracted").resolve())


if __name__ == "__main__":
    unittest.main()
