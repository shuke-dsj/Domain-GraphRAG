"""批次 1 严格契约验收测试（对应 P1-01, P1-02, P1-04, P1-05, P1-06, G-01, G-02, G-11）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import warnings

from fastapi.testclient import TestClient

from src.config.settings import Settings
from src.embedding import clear_embedding_model_cache, load_embedding_model
from src.errors import ErrorCode, LLMError
from src.extraction.chunker import SmartChunker
from src.llm.deepseek import DeepSeekAdapter
from src.pipeline.query import QueryPipeline
from src.retrieval.ppr_engine import RecognitionMemoryFilter
from src.retrieval.reranker import DEFAULT_RERANKER_MODEL, Reranker, clear_reranker_model_cache
from src.storage.vector_index import VectorIndexManager
import src.web.app as web

ROOT = Path(__file__).resolve().parents[1]
LOCAL_EMB = ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2"
LOCAL_BGE_RERANKER = ROOT / "models" / "bge-reranker-base"


class Batch1RemediationTests(unittest.TestCase):
    def test_p1_01_chinese_reranker_and_ms_marco_cjk_guard(self):
        cfg = Settings.load(str(ROOT / "config.yaml"))
        self.assertIn("bge-reranker", cfg.reranker.get("model_name", ""))
        self.assertIn("bge-reranker", DEFAULT_RERANKER_MODEL)

        # 纯英文 ms-marco 遇中文输入时必须拦截，不得静默打低分误杀 Fact 种子
        en_reranker = Reranker(model_name="models/ms-marco-MiniLM-L-6-v2", device="cpu", offline_mode=True)
        en_reranker._model = SimpleNamespace(predict=lambda pairs, **kw: [-9.0 for _ in pairs])
        self.assertFalse(en_reranker.supports_text("核磁共振测井孔隙度"))
        out = en_reranker.rerank(
            "核磁共振测井如何测量孔隙度？",
            [{"path_text": "核磁共振测量孔隙度", "vector_score": 0.9}],
            top_n=1,
        )
        self.assertEqual(en_reranker.last_mode, "vector_fallback")
        self.assertTrue(en_reranker.last_degraded)
        self.assertEqual(out[0]["rerank_score"], 0.9)

        facts = [
            {"fact_id": "f1", "statement": "核磁共振测井通过T2谱测量砂岩有效孔隙度。", "rrf_score": 0.032},
            {"fact_id": "f2", "statement": "砂岩储层有效孔隙度通常高于泥岩。", "rrf_score": 0.029},
        ]
        kept_guarded = RecognitionMemoryFilter().filter_facts("核磁共振测井孔隙度", facts, reranker=en_reranker)
        self.assertEqual([f["fact_id"] for f in kept_guarded], ["f1", "f2"])

        if LOCAL_BGE_RERANKER.is_dir():
            clear_reranker_model_cache()
            cn_reranker = Reranker(model_name=str(LOCAL_BGE_RERANKER), device="cpu", offline_mode=True)
            scored = cn_reranker.rerank(
                "核磁共振测井如何测量砂岩有效孔隙度？",
                [
                    {"path_text": "办公室桌椅采购申请流程与报销清单。", "vector_score": 0.8},
                    {"path_text": "核磁共振测井通过T2谱分布测量砂岩有效孔隙度。", "vector_score": 0.5},
                ],
                top_n=2,
            )
            self.assertEqual(cn_reranker.last_mode, "cross_encoder")
            self.assertFalse(cn_reranker.last_degraded)
            self.assertIn("T2谱", scored[0]["path_text"])
            self.assertGreater(scored[0]["rerank_score"], 0.6)
            self.assertLess(scored[1]["rerank_score"], 0.35)

    def test_p1_02_child_contextual_chunks_fit_within_128_token_budget(self):
        cfg = Settings.load(str(ROOT / "config.yaml"))
        child_target = cfg.extraction.get("child_target_tokens")
        child_overlap = cfg.extraction.get("child_overlap_tokens")
        self.assertIsInstance(child_target, int)
        self.assertLessEqual(child_target, 110)
        self.assertIsNotNone(child_overlap)

        chunker = SmartChunker(target_tokens=600, min_tokens=150)
        long_doc = "# 第一章 储层岩石物理与测井解释规范详细总则\n\n## 1.1 核磁共振测井参数配置标准与误差控制\n\n" + "\n\n".join(
            [
                f"第{i}段：细砂岩原生粒间孔隙结构复杂，核磁共振测井通过多回波间隔观测 T2 谱分布以区分束缚流体和可动流体饱和度，并依据地区经验设定 T2 截止值 33ms 进行储层有效孔隙度定量标定。"
                for i in range(1, 14)
            ]
        )
        _, children = chunker.chunk_hierarchical(
            long_doc,
            source_doc="2026年测井分析与地质解释手册_v3.md",
            child_target_tokens=child_target,
            child_overlap_tokens=child_overlap,
        )
        self.assertGreater(len(children), 3)
        for ch in children:
            ctx_tokens = chunker.count_tokens(ch.contextual_text)
            self.assertLessEqual(ctx_tokens, 128, f"Child contextual_text exceeded 128 tokens: {ctx_tokens}")

    def test_p1_04_and_g01_versioned_index_cold_start_dim_and_three_index_gate(self):
        cfg = Settings.load(str(ROOT / "config.yaml"))
        self.assertTrue(cfg.embedding.get("versioned_index"))

        mock_client = MagicMock()
        mock_client.graph_name = "g_mig"
        mock_client.run.return_value = [
            {"name": "entity_description_vector", "state": "ONLINE", "options": {"vector.dimensions": 384}},
            {"name": "entity_vec_paraphrase_multilingual_minilm_l12_v2_384", "state": "ONLINE", "options": {"vector.dimensions": 384}},
            {"name": "chunk_vec_paraphrase_multilingual_minilm_l12_v2_384", "state": "ONLINE", "options": {"vector.dimensions": 384}},
            {"name": "fact_vec_paraphrase_multilingual_minilm_l12_v2_384", "state": "ONLINE", "options": {"vector.dimensions": 384}},
        ]
        vm = VectorIndexManager(mock_client, model_name="paraphrase-multilingual-MiniLM-L12-v2", versioned_index=True)
        vm._dim = 384
        legacy = vm.list_legacy_indexes()
        self.assertEqual([r["name"] for r in legacy], ["entity_description_vector"])

        # G-01: _dim 为 None 的首次查询不得跳过维度门禁，且必须校对三类索引
        qp = QueryPipeline.__new__(QueryPipeline)
        qp.settings = SimpleNamespace(retrieval={"top_n_paths": 5, "reranker_threshold": None})
        dim_access = {"calls": 0}

        class LazyDimVM:
            _dim = None
            active_index_name = "entity_vec_m_384"
            chunk_index_name = "chunk_vec_m_384"
            fact_index_name = "fact_vec_m_384"

            @property
            def dim(self):
                dim_access["calls"] += 1
                self._dim = 768
                return 768

            @staticmethod
            def _index_dimension(opts):
                return opts.get("vector.dimensions")

            @staticmethod
            def get_all_index_infos():
                return {
                    "entity": {"state": "ONLINE", "options": {"vector.dimensions": 768}},
                    "chunk": {"state": "ONLINE", "options": {"vector.dimensions": 768}},
                    "fact": {"state": "ONLINE", "options": {"vector.dimensions": 384}},
                }

        qp.vector_index = LazyDimVM()
        qp.hybrid_search = SimpleNamespace(search=lambda *a, **k: [])
        qp.reranker = SimpleNamespace(last_mode="none", last_error=None)
        res = qp.ask("测试三索引维度门禁")
        self.assertGreaterEqual(dim_access["calls"], 1)
        self.assertEqual(res["error_code"], ErrorCode.INDEX_DIMENSION_MISMATCH.value)

    def test_p1_05_and_g11_thread_safe_deepseek_semaphore_jitter_and_circuit_breaker(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            adapter = DeepSeekAdapter(api_key="k", max_inflight=2, max_retries=1, circuit_breaker_threshold=2, circuit_breaker_cooldown_sec=30.0)
            self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

        explicit_adapter = DeepSeekAdapter(
            api_key="k",
            base_url="https://api.example.invalid/v1",
            default_model="deepseek-chat",
            max_retries=1,
            max_inflight=2,
            temperature=0.15,
            max_tokens=2048,
            circuit_breaker_threshold=3,
            circuit_breaker_cooldown_sec=30.0,
        )

        active = {"cur": 0, "peak": 0}
        active_lock = threading.Lock()
        captured_payloads: list[dict] = []

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            req_id = headers["X-Request-ID"]
            with active_lock:
                active["cur"] += 1
                active["peak"] = max(active["peak"], active["cur"])
                captured_payloads.append(dict(json))
            try:
                time.sleep(0.02)
                body = {
                    "choices": [{"message": {"content": '{"entities": [], "relations": [], "facts": []}'}}],
                    "usage": {"total_tokens": sum(ord(ch) for ch in req_id[:4])},
                }
                resp = MagicMock(status_code=200)
                resp.json.return_value = body
                return resp
            finally:
                with active_lock:
                    active["cur"] -= 1

        def run_worker(idx: int):
            out = explicit_adapter.extract_entities(f"chunk-{idx}", chunk_id=f"c{idx}", chunk_preview=f"p{idx}")
            rid = explicit_adapter.last_request_id
            expected_tokens = sum(ord(ch) for ch in rid[:4])
            return rid, explicit_adapter.last_usage.get("total_tokens"), expected_tokens, out

        with patch("src.llm.deepseek.requests.post", side_effect=fake_post), patch.object(
            DeepSeekAdapter, "_save_response_log", return_value=None
        ):
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(run_worker, range(12)))

        self.assertLessEqual(active["peak"], 2)
        self.assertEqual(len({r[0] for r in results}), 12)
        for rid, got_tok, exp_tok, _ in results:
            self.assertEqual(got_tok, exp_tok)
        self.assertTrue(all(p["temperature"] == 0.15 and p["max_tokens"] == 2048 for p in captured_payloads))

        # 测试连续失败熔断与备用地址切换
        cb_adapter = DeepSeekAdapter(
            api_key="k",
            base_url="https://primary.invalid/v1",
            default_model="primary-model",
            max_retries=1,
            circuit_breaker_threshold=2,
            circuit_breaker_cooldown_sec=30.0,
            backup_base_url="https://backup.invalid/v1",
            backup_model="backup-model",
        )
        sleep_calls: list[float] = []
        hit_urls: list[tuple[str, str]] = []

        def flaky_or_backup(url, headers=None, json=None, timeout=None, stream=False):
            hit_urls.append((url, json["model"]))
            if "primary.invalid" in url:
                r = MagicMock(status_code=503)
                return r
            ok = MagicMock(status_code=200)
            ok.json.return_value = {"choices": [{"message": {"content": "backup-ok"}}]}
            return ok

        with (
            patch("src.llm.deepseek.requests.post", side_effect=flaky_or_backup),
            patch("src.llm.deepseek.time.sleep", side_effect=lambda sec: sleep_calls.append(sec)),
            patch("src.llm.deepseek.random.uniform", return_value=0.12),
        ):
            for _ in range(2):
                with self.assertRaises(LLMError):
                    cb_adapter.chat([{"role": "user", "content": "hi"}])
            self.assertTrue(cb_adapter.is_circuit_open())
            self.assertTrue(any(abs(s - 0.37) < 1e-6 for s in sleep_calls))
            backup_res = cb_adapter.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(backup_res, "backup-ok")
            self.assertEqual(hit_urls[-1], ("https://backup.invalid/v1/chat/completions", "backup-model"))

    def test_p1_06_and_g02_web_sig_narrow_lock_external_turns_and_zero_reload_readyz(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            emb_path = str(LOCAL_EMB) if LOCAL_EMB.is_dir() else "paraphrase-multilingual-MiniLM-L12-v2"
            test_settings = SimpleNamespace(
                config_path=ROOT / "config.yaml",
                neo4j={"uri": "bolt://localhost:7687", "user": "neo4j", "password": "pw", "database": "neo4j", "graph": "g1"},
                embedding={"model_name": emb_path, "device": "cpu", "offline_mode": True, "versioned_index": True},
                extraction={"chunk_target_tokens": 1500, "chunk_min_tokens": 512, "child_target_tokens": 100, "child_overlap_tokens": 20},
                retrieval={"top_n_paths": 5, "reranker_threshold": None},
                reranker={"model_name": str(LOCAL_BGE_RERANKER) if LOCAL_BGE_RERANKER.is_dir() else "bge", "device": "cpu"},
                llm={"api_key": "k", "base_url": "https://api.example.invalid/v1", "default_model": "m1"},
                paths={"extracted_dir": str(tmp_path / "extracted")},
                domain="petroleum.yaml",
            )
            v_ent = VectorIndexManager.build_versioned_index_name(emb_path, 384, prefix="entity_vec")
            v_chk = VectorIndexManager.build_versioned_index_name(emb_path, 384, prefix="chunk_vec")
            v_fct = VectorIndexManager.build_versioned_index_name(emb_path, 384, prefix="fact_vec")
            fake_client = SimpleNamespace(
                graph_name="g1",
                run=lambda cypher, params=None: (
                    [{"name": v_ent, "state": "ONLINE", "options": {"vector.dimensions": 384}},
                     {"name": v_chk, "state": "ONLINE", "options": {"vector.dimensions": 384}},
                     {"name": v_fct, "state": "ONLINE", "options": {"vector.dimensions": 384}}]
                    if "SHOW VECTOR INDEXES" in cypher
                    else [{"ok": 1}]
                ),
                close=lambda: None,
            )

            overlap_barrier = threading.Barrier(2, timeout=2.0)

            class ConcurrentFakeQP:
                build_calls = 0

                def __init__(self, cfg, llm_obj):
                    ConcurrentFakeQP.build_calls += 1
                    self.cfg = cfg

                def ask(self, query, conversation_context=""):
                    # 若仍在同会话锁内执行，第2个请求无法到达 barrier 会超时死锁！
                    overlap_barrier.wait()
                    return {
                        "answer": f"砂岩有效孔隙度结论[c1]: {'详情' * 80}",
                        "context": "长原文" * 100,
                        "paths": [{"entry_entity": "砂岩"}],
                        "sources": [{"chunk_id": "c1", "text": "砂岩长文本" * 100}],
                        "retrieval_status": "ok",
                    }

                def close(self):
                    pass

            clear_embedding_model_cache()
            clear_reranker_model_cache()
            web.reset_runtime_caches()
            emb_loads = {"n": 0}

            def counting_emb_loader(*args, **kwargs):
                emb_loads["n"] += 1
                return SimpleNamespace(get_embedding_dimension=lambda: 384)

            try:
                with (
                    patch.object(web, "settings", test_settings),
                    patch.object(web, "DATA", tmp_path / "web"),
                    patch.object(web, "DB", tmp_path / "web" / "jobs.sqlite3"),
                    patch.object(web, "create_llm", return_value=SimpleNamespace(is_circuit_open=lambda: False)),
                    patch.object(web, "client", return_value=fake_client),
                    patch.object(web, "QueryPipeline", ConcurrentFakeQP),
                    patch("src.embedding.SentenceTransformer", side_effect=counting_emb_loader),
                    patch("src.retrieval.reranker.load_reranker_model", return_value=object()),
                    TestClient(web.app) as api,
                ):
                    # 1) /readyz 连续调用两次，Embedding 模型权重只加载 1 次
                    r1 = api.get("/readyz")
                    r2 = api.get("/readyz")
                    self.assertEqual(r1.status_code, 200, r1.text)
                    self.assertEqual(r2.status_code, 200, r2.text)
                    self.assertEqual(emb_loads["n"], 1)
                    self.assertIn("chunk", r1.json()["checks"]["vector_index"]["indexes"])

                    # 2) 配置变更时 QueryPipeline 单例自动感知并重建
                    web.get_query_pipeline()
                    self.assertEqual(ConcurrentFakeQP.build_calls, 1)
                    test_settings.reranker["model_name"] = "another-reranker"
                    web.get_query_pipeline()
                    self.assertEqual(ConcurrentFakeQP.build_calls, 2)

                    # 3) 同会话两个请求并发调用 /api/ask 必须能真正并发进入 pipeline.ask（不互锁）
                    sid = api.post("/api/sessions").json()["id"]
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        f1 = pool.submit(api.post, "/api/ask", json={"question": "q1", "session_id": sid})
                        f2 = pool.submit(api.post, "/api/ask", json={"question": "q2", "session_id": sid})
                        res1, res2 = f1.result(), f2.result()
                    self.assertEqual(res1.status_code, 200)
                    self.assertEqual(res2.status_code, 200)

                    # 4) 验证 SQLite chat_turns.result 已外置为小指针，而 /api/sessions/{sid} 完整还原
                    db = sqlite3.connect(tmp_path / "web" / "jobs.sqlite3")
                    try:
                        raw_rows = db.execute("SELECT result FROM chat_turns WHERE session_id=?", (sid,)).fetchall()
                    finally:
                        db.close()
                    self.assertEqual(len(raw_rows), 2)
                    for (raw_json,) in raw_rows:
                        self.assertLess(len(raw_json), 512)
                        stub = json.loads(raw_json)
                        self.assertIn("_external_ref", stub)
                    detail = api.get(f"/api/sessions/{sid}").json()
                    self.assertEqual(len(detail["turns"]), 2)
                    self.assertIn("砂岩有效孔隙度结论", detail["turns"][0]["result"]["answer"])

                    # 5) 删除会话后必须释放 _session_locks 并清理外置 turns 目录
                    del_resp = api.delete(f"/api/sessions/{sid}")
                    self.assertEqual(del_resp.status_code, 200)
                    self.assertNotIn(sid, web._session_locks)
                    self.assertFalse((tmp_path / "web" / "turns" / sid).exists())
            finally:
                web.reset_runtime_caches()
                clear_embedding_model_cache()
                clear_reranker_model_cache()


if __name__ == "__main__":
    unittest.main()
