import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.errors import ErrorCode, GraphRAGError
import src.web.app as web


class Batch1WebContractTests(unittest.TestCase):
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

    def test_graphrag_error_handler_returns_structured_payload_and_trace_id(self):
        def raise_err(*_a, **_kw):
            raise GraphRAGError("模拟索引维度不匹配", error_code=ErrorCode.INDEX_DIMENSION_MISMATCH)

        with patch.object(web, "get_neo4j_client", side_effect=raise_err):
            resp = self.client.post(
                "/api/synonyms/rollback",
                json={"run_id": "run_x"},
                headers={"X-Trace-ID": "abcd1234ef567890"},
            )
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.headers.get("X-Trace-ID"), "abcd1234ef567890")
        body = resp.json()
        self.assertEqual(body["error_code"], "INDEX_DIMENSION_MISMATCH")
        self.assertEqual(body["retryable"], False)
        self.assertEqual(body["trace_id"], "abcd1234ef567890")
        self.assertIn("模拟索引维度不匹配", body["detail"])

    def test_rename_session_contract(self):
        sid = self.client.post("/api/sessions").json()["id"]
        ok = self.client.patch(f"/api/sessions/{sid}", json={"title": "砂岩孔隙度专题"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["title"], "砂岩孔隙度专题")
        detail = self.client.get(f"/api/sessions/{sid}").json()
        self.assertEqual(detail["title"], "砂岩孔隙度专题")

        blank = self.client.patch(f"/api/sessions/{sid}", json={"title": "   "})
        self.assertEqual(blank.status_code, 422)

        missing = self.client.patch("/api/sessions/nonexistent", json={"title": "新标题"})
        self.assertEqual(missing.status_code, 404)

    def test_document_manifest_endpoint(self):
        up = self.client.post("/api/documents", json={"name": "spec.md", "text": "测井参数表正文"}).json()
        job_id = up["id"]
        doc_dir = Path(self.tmp.name) / "extracted_docs" / "documents" / job_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / "manifest.json").write_text(
            json.dumps({"schema_version": "2.0", "status": "completed", "outputs_checksum": "chk123"}),
            encoding="utf-8",
        )

        class FakeClient:
            graph_name = "petroleum"

            def run(self, cypher, params=None):
                if "count(DISTINCT ch)" in cypher:
                    return [{"chunks": 4, "facts": 9}]
                return [
                    {
                        "chunk_id": "c_01",
                        "position": 0,
                        "section_path": "第2章 > 2.1 NMR参数",
                        "contains_table": True,
                        "preview": "| 岩性 | T2截止值 |\n|---|---|\n| 砂岩 | 33ms |",
                    }
                ]

        with (
            patch.object(web, "ROOT", Path(self.tmp.name)),
            patch.dict(web.settings.paths, {"extracted_dir": "extracted_docs"}),
            patch.object(web, "get_neo4j_client", return_value=FakeClient()),
        ):
            resp = self.client.get(f"/api/documents/{job_id}/manifest")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["document_id"], job_id)
        self.assertEqual(data["manifest"]["schema_version"], "2.0")
        self.assertEqual(data["graph_stats"]["chunks"], 4)
        self.assertEqual(data["graph_stats"]["facts"], 9)
        self.assertEqual(len(data["chunk_previews"]), 1)
        self.assertTrue(data["chunk_previews"][0]["contains_table"])

    def test_put_document_async_mode_202_and_sync_default_200(self):
        up = self.client.post("/api/documents", json={"name": "v1.md", "text": "版本一内容"}).json()
        job_id = up["id"]

        resp_async = self.client.put(
            f"/api/documents/{job_id}?async_mode=true",
            json={"name": "v2.md", "text": "版本二新内容"},
        )
        self.assertEqual(resp_async.status_code, 202)
        body = resp_async.json()
        self.assertTrue(body["accepted"])
        self.assertEqual(body["status"], "running")
        self.assertEqual(body["stage"], "replacing")
        self.assertEqual(web.executor.submit.call_count, 2)

        fake_report = {"v2_result": {"chunks": 3}, "gc_report": {"deleted_chunks": 2}}
        with patch.object(web, "_perform_replace", return_value=fake_report):
            resp_sync = self.client.put(
                f"/api/documents/{job_id}",
                json={"name": "v2.md", "text": "版本二同步内容"},
            )
        self.assertEqual(resp_sync.status_code, 200)
        self.assertTrue(resp_sync.json()["replaced"])

    def test_sse_stream_headers_raw_answer_and_error_frame(self):
        class InterceptedStreamPipeline:
            def __init__(self, *args):
                pass

            def stream_ask(self, query, conversation_context="", intent="local"):
                yield (
                    "sources",
                    {
                        "paths": [],
                        "sources": [{"chunk_id": "c1", "text": "原文"}],
                        "retrieval_mode": "hipporag2_ppr",
                        "reranker_mode": "cross_encoder",
                        "reranker_degraded": False,
                    },
                )
                yield ("delta", {"text": "未经核验草稿"})
                yield (
                    "done",
                    {
                        "answer": "模型回答部分表述与引用原文依据不符，已触发忠实度门禁拦截。",
                        "raw_answer": "未经核验草稿",
                        "retrieval_status": "faithfulness_failed",
                        "error_code": ErrorCode.CITATION_MISSING.value,
                        "claims": [{"text": "未经核验草稿", "citation_ids": [], "supported": False, "faithful": False}],
                        "metrics": {"retrieval_ms": 10.2, "rerank_ms": 5.1, "answer_ms": 80.0, "total_ms": 95.3},
                    },
                )

            def close(self):
                pass

        with (
            patch.object(web, "create_llm", return_value=object()),
            patch.object(web, "QueryPipeline", InterceptedStreamPipeline),
        ):
            resp = self.client.post(
                "/api/ask/stream",
                json={"question": "测试门禁"},
                headers={"X-Trace-ID": "1122334455667788"},
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("cache-control"), "no-cache")
        self.assertEqual(resp.headers.get("x-accel-buffering"), "no")
        self.assertIn("未经核验草稿", resp.text)
        self.assertIn("faithfulness_failed", resp.text)
        self.assertIn("1122334455667788", resp.text)

        class FailingStreamPipeline:
            def __init__(self, *args):
                pass

            def stream_ask(self, query, conversation_context="", intent="local"):
                yield ("sources", {"paths": [], "sources": []})
                raise GraphRAGError("上游 LLM 超时", error_code=ErrorCode.LLM_TIMEOUT)

            def close(self):
                pass

        web.reset_runtime_caches()
        with (
            patch.object(web, "create_llm", return_value=object()),
            patch.object(web, "QueryPipeline", FailingStreamPipeline),
        ):
            err_resp = self.client.post("/api/ask/stream", json={"question": "测试断流"})
        self.assertEqual(err_resp.status_code, 200)
        self.assertIn("event: error", err_resp.text)
        self.assertIn("LLM_TIMEOUT", err_resp.text)


if __name__ == "__main__":
    unittest.main()
