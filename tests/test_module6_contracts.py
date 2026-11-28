from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import src.web.app as web


class Module6WebConcurrencyAndContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_patch = patch.object(web, "DATA", Path(self.tmp.name))
        self.db_patch = patch.object(web, "DB", Path(self.tmp.name) / "jobs.sqlite3")
        self.submit_patch = patch.object(web.executor, "submit")
        self.data_patch.start()
        self.db_patch.start()
        self.submit_patch.start()
        web.reset_runtime_caches()
        self.client = TestClient(web.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        web.reset_runtime_caches()
        self.submit_patch.stop()
        self.db_patch.stop()
        self.data_patch.stop()
        self.tmp.cleanup()

    def test_singleton_pipeline_reused_and_16_sessions_run_concurrently(self):
        init_count = {"n": 0}
        init_lock = threading.Lock()

        class ConcurrentFakePipeline:
            def __init__(self, *args):
                with init_lock:
                    init_count["n"] += 1

            def ask(self, query, conversation_context=""):
                time.sleep(0.15)
                return {
                    "answer": f"回复:{query}[c1]",
                    "paths": [{"entry_entity": "砂岩"}],
                    "sources": [{"chunk_id": "c1", "text": "原文"}],
                    "retrieval_status": "ok",
                }

            def close(self):
                pass

        sids = [self.client.post("/api/sessions").json()["id"] for _ in range(16)]
        with (
            patch.object(web, "create_llm", return_value=object()),
            patch.object(web, "QueryPipeline", ConcurrentFakePipeline),
        ):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=16) as pool:
                responses = list(
                    pool.map(
                        lambda i: self.client.post(
                            "/api/ask",
                            json={"question": f"问题{i}", "session_id": sids[i]},
                        ),
                        range(16),
                    )
                )
            elapsed = time.perf_counter() - t0

        self.assertEqual(init_count["n"], 1)
        self.assertLess(elapsed, 1.2)  # 若存在全局锁串行，16 * 0.15s >= 2.4s 必然超时失败
        for i, resp in enumerate(responses):
            self.assertEqual(resp.status_code, 200)
            self.assertIn(f"回复:问题{i}", resp.json()["answer"])
            self.assertTrue(resp.headers.get("X-Trace-ID"))

    def test_healthz_and_readyz_fault_classifications(self):
        # 1. /healthz 即使 Neo4j 宕机也必须返回 200
        with patch.object(web, "get_neo4j_client", side_effect=RuntimeError("neo4j down")):
            hz = self.client.get("/healthz")
            self.assertEqual(hz.status_code, 200)
            self.assertEqual(hz.json()["status"], "alive")

            rz_down = self.client.get("/readyz")
            self.assertEqual(rz_down.status_code, 503)
            self.assertEqual(rz_down.json()["error_code"], "NEO4J_UNAVAILABLE")

        fake_client = SimpleNamespace(graph_name="g", run=lambda *a, **k: [{"1": 1}])

        # 2. 索引 POPULATING -> 503 INDEX_NOT_READY
        fake_vm_pop = SimpleNamespace(
            get_index_info=lambda: {"state": "POPULATING", "options": {"vector.dimensions": 384}},
            _index_dimension=lambda opts: 384,
            dim=384,
        )
        with (
            patch.object(web, "get_neo4j_client", return_value=fake_client),
            patch.object(web, "VectorIndexManager", return_value=fake_vm_pop),
        ):
            rz_pop = self.client.get("/readyz")
            self.assertEqual(rz_pop.status_code, 503)
            self.assertEqual(rz_pop.json()["error_code"], "INDEX_NOT_READY")

        # 3. 索引维度不匹配 -> 503 INDEX_DIMENSION_MISMATCH
        fake_vm_dim = SimpleNamespace(
            get_index_info=lambda: {"state": "ONLINE", "options": {"vector.dimensions": 768}},
            _index_dimension=lambda opts: 768,
            dim=384,
        )
        with (
            patch.object(web, "get_neo4j_client", return_value=fake_client),
            patch.object(web, "VectorIndexManager", return_value=fake_vm_dim),
        ):
            rz_dim = self.client.get("/readyz")
            self.assertEqual(rz_dim.status_code, 503)
            self.assertEqual(rz_dim.json()["error_code"], "INDEX_DIMENSION_MISMATCH")

        # 4. 全部正常 -> 200 ready
        fake_vm_ok = SimpleNamespace(
            get_index_info=lambda: {"state": "ONLINE", "options": {"vector.dimensions": 384}},
            _index_dimension=lambda opts: 384,
            dim=384,
        )
        with (
            patch.object(web, "get_neo4j_client", return_value=fake_client),
            patch.object(web, "VectorIndexManager", return_value=fake_vm_ok),
        ):
            rz_ok = self.client.get("/readyz")
            self.assertEqual(rz_ok.status_code, 200)
            self.assertEqual(rz_ok.json()["status"], "ready")

    def test_sse_ask_stream_and_externalized_upload_delete_gc(self):
        class StreamFakePipeline:
            def __init__(self, *args):
                pass

            def ask(self, query, conversation_context=""):
                return {
                    "answer": "砂岩属于有效储层[c1]。",
                    "paths": [{"entry_entity": "砂岩"}],
                    "sources": [{"chunk_id": "c1", "text": "原文"}],
                    "retrieval_status": "ok",
                    "retrieval_mode": "hipporag2_ppr",
                    "reranker_mode": "cross_encoder",
                    "claims": [{"text": "砂岩属于有效储层[c1]。", "citation_ids": ["c1"], "supported": True}],
                    "metrics": {"total_ms": 12.5},
                }

            def close(self):
                pass

        with (
            patch.object(web, "create_llm", return_value=object()),
            patch.object(web, "QueryPipeline", StreamFakePipeline),
        ):
            resp = self.client.post("/api/ask/stream", json={"question": "砂岩是什么？"})
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.headers["content-type"].startswith("text/event-stream"))
            body = resp.text
            for ev in ("event: meta", "event: sources", "event: delta", "event: done"):
                self.assertIn(ev, body)
            self.assertIn("砂岩属于有效储层", body)

        # 上传大文本外置存储 + DELETE /api/documents/{id} GC
        up = self.client.post("/api/documents", json={"name": "test_doc.md", "text": "砂岩孔隙度测试全文"})
        self.assertEqual(up.status_code, 200)
        job_id = up.json()["id"]
        self.assertTrue((Path(self.tmp.name) / "uploads" / f"{job_id}.txt").is_file())
        db = sqlite3.connect(Path(self.tmp.name) / "jobs.sqlite3")
        try:
            row = db.execute("SELECT text FROM jobs WHERE id=?", (job_id,)).fetchone()
            self.assertEqual(row[0], "")  # SQLite 中不存正文大文本
        finally:
            db.close()

        fake_lifecycle = MagicMock()
        fake_lifecycle.delete_document.return_value = {
            "deleted_chunks": 1,
            "deleted_facts": 1,
            "deleted_relations": 0,
            "updated_relations": 0,
            "deleted_orphan_entities": 1,
        }
        with (
            patch.object(web, "get_neo4j_client", return_value=SimpleNamespace(graph_name="g")),
            patch.object(web, "DocumentLifecycleManager", return_value=fake_lifecycle),
        ):
            del_resp = self.client.delete(f"/api/documents/{job_id}")
            self.assertEqual(del_resp.status_code, 200)
            self.assertTrue(del_resp.json()["deleted"])
            self.assertFalse((Path(self.tmp.name) / "uploads" / f"{job_id}.txt").exists())
            fake_lifecycle.delete_document.assert_called_once_with(job_id)


if __name__ == "__main__":
    unittest.main()
