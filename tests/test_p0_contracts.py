import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.config.settings import Settings
from src.llm.deepseek import DeepSeekAdapter
from src.pipeline.query import QueryPipeline
from src.retrieval.hybrid_search import HybridSearchEngine
from src.storage.graph_builder import GraphBuilder
from src.storage.vector_index import VectorIndexManager
from src.extraction.persistence import save_extraction_results
from src.extraction.models import Entity, ExtractionResult


class P0ContractTests(unittest.TestCase):
    def test_claim_golden_set(self):
        cases = json.loads((Path(__file__).with_name("golden_claims.json")).read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 15)
        for case in cases:
            sources_by_id = {s["chunk_id"]: s for s in case["sources"]}
            cited, claims = QueryPipeline._verify_citations(case["answer"], set(sources_by_id.keys()))
            self.assertEqual(cited, case["expected_supported"], case)
            if cited:
                faithful, _ = QueryPipeline._verify_faithfulness(claims, sources_by_id)
                self.assertEqual(faithful, case["expected_faithful"], case)
    def test_cli_rejects_multiple_ingest_inputs(self):
        result = subprocess.run(
            [sys.executable, "main.py", "ingest", "--file", "a.txt", "--text", "内容"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("not allowed with argument", result.stderr)

    def test_settings_cache_isolated_and_invalid_config_fails_fast(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            base = {
                "llm": {"base_url": "https://example.invalid/v1", "default_model": "model"},
                "neo4j": {"uri": "bolt://localhost:7687"},
                "extraction": {"chunk_target_tokens": 100, "chunk_min_tokens": 10},
                "retrieval": {"top_n_paths": 3, "default_hop_depth": 1},
                "embedding": {"device": "cpu"},
                "reranker": {"device": "cpu"},
            }
            import yaml
            first = root / "first.yaml"
            second = root / "second.yaml"
            first.write_text(yaml.safe_dump(base), encoding="utf-8")
            changed = dict(base)
            changed["llm"] = {**base["llm"], "default_model": "other"}
            second.write_text(yaml.safe_dump(changed), encoding="utf-8")
            Settings.reset_cache()
            self.assertNotEqual(Settings.load(first).llm["default_model"], Settings.load(second).llm["default_model"])
            invalid = dict(base)
            invalid["extraction"] = {"chunk_target_tokens": 1, "chunk_min_tokens": 2}
            bad = root / "bad.yaml"
            bad.write_text(yaml.safe_dump(invalid), encoding="utf-8")
            with self.assertRaises(ValueError):
                Settings.load(bad)

    @patch("src.llm.deepseek.time.sleep")
    @patch("src.llm.deepseek.requests.post")
    def test_llm_retries_only_transient_errors(self, post, sleep):
        transient = [SimpleNamespace(status_code=500), SimpleNamespace(status_code=429)]
        success = MagicMock(status_code=200)
        success.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        post.side_effect = transient + [success]
        model = DeepSeekAdapter("secret", "https://example.invalid/v1", "model", timeout=3, max_retries=2)
        self.assertEqual(model.chat([{"role": "user", "content": "hi"}]), "ok")
        self.assertEqual(post.call_count, 3)
        self.assertTrue(all(call.kwargs["timeout"] == 3 for call in post.call_args_list))
        self.assertEqual(sleep.call_count, 2)

    def test_graph_builder_rejects_relation_endpoint_loss(self):
        client = SimpleNamespace(graph_name="g", execute_write_batch=MagicMock())
        builder = GraphBuilder(client)
        with self.assertRaises(ValueError):
            builder.write_document(
                [{"chunk_id": "c", "text": "x", "source_doc": "s", "document_id": "d", "position": 1}],
                [{"name": "A", "type": "x", "description": "", "aliases": [], "chunk_id": "c"}],
                [{"source": "A", "target": "B", "relation_type": "r", "evidence": "", "chunk_id": "c"}],
            )
        client.execute_write_batch.assert_not_called()

    def test_vector_index_creation_failure_is_visible(self):
        client = SimpleNamespace(run=MagicMock(side_effect=RuntimeError("index down")))
        manager = VectorIndexManager(client)
        manager._dim = 384
        self.assertFalse(manager.create_index())

    def test_vector_index_dimension_mismatch_is_rejected(self):
        client = SimpleNamespace(run=lambda *args, **kwargs: [{
            "name": "entity_description_vector",
            "state": "ONLINE",
            "populationPercent": 100.0,
            "options": {"vector.dimensions": 768},
        }])
        manager = VectorIndexManager(client)
        manager._dim = 384
        with self.assertRaises(ValueError):
            manager.wait_until_online(timeout=0)

    def test_vector_index_not_online_is_not_ready(self):
        client = SimpleNamespace(run=lambda *args, **kwargs: [{
            "name": "entity_description_vector",
            "state": "POPULATING",
            "populationPercent": 10.0,
            "options": {"vector.dimensions": 384},
        }])
        manager = VectorIndexManager(client)
        manager._dim = 384
        self.assertFalse(manager.wait_until_online(timeout=0))

    def test_neo4j_batch_propagates_failure_for_driver_rollback(self):
        class Result:
            def consume(self):
                return None

        class Tx:
            def __init__(self):
                self.calls = []

            def run(self, cypher, params):
                self.calls.append(cypher)
                if cypher == "FAIL":
                    raise RuntimeError("injected write failure")
                return Result()

        class Session:
            def __init__(self):
                self.tx = Tx()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute_write(self, callback):
                return callback(self.tx)

        from src.storage.neo4j_client import Neo4jClient
        client = Neo4jClient.__new__(Neo4jClient)
        session = Session()
        client.session = lambda: session
        with self.assertRaises(RuntimeError):
            client.execute_write_batch([("CREATE", {}), ("FAIL", {})])
        self.assertEqual(session.tx.calls, ["CREATE", "FAIL"])

    def test_extraction_persistence_replaces_files_atomically(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            save_extraction_results(
                [ExtractionResult(chunk_id="c1", chunk_text="text", entities=[Entity(name="A", type="x")])],
                output,
            )
            self.assertEqual(json.loads((output / "entities.json").read_text(encoding="utf-8"))[0]["name"], "A")
            self.assertFalse((output / "entities.json.tmp").exists())

    def test_query_requires_all_evidence_and_a_citation(self):
        pipeline = QueryPipeline.__new__(QueryPipeline)
        pipeline.settings = SimpleNamespace(retrieval={"top_n_paths": 10, "reranker_threshold": 0})
        pipeline.vector_index = SimpleNamespace(embed_and_update_entities=lambda: None)
        pipeline.hybrid_search = SimpleNamespace(
            search=lambda q: [{"path_text": "A→B", "evidence_ids": [["present", "missing"]]}],
            last_mode="neo4j_vector",
        )
        from src.retrieval.reranker import Reranker
        pipeline.reranker = Reranker()
        pipeline.reranker._model = SimpleNamespace(predict=lambda *a, **kw: [1.0])
        pipeline.client = SimpleNamespace(graph_name="g", run=lambda *a, **kw: [{"chunk_id": "present", "source_doc": "a", "text": "e", "position": 1}])
        pipeline.llm = SimpleNamespace(answer=MagicMock(return_value="回答 [present]"))
        self.assertEqual(pipeline.ask("问题")["retrieval_status"], "no_evidence")

    def test_query_fails_closed_when_index_is_not_ready(self):
        pipeline = QueryPipeline.__new__(QueryPipeline)
        pipeline.vector_index = SimpleNamespace(get_index_info=lambda: {"state": "POPULATING"})
        result = pipeline.ask("问题")
        self.assertEqual(result["retrieval_status"], "INDEX_NOT_READY")

    def test_claim_level_provenance_requires_each_claim_citation(self):
        pipeline = QueryPipeline.__new__(QueryPipeline)
        pipeline.settings = SimpleNamespace(retrieval={"top_n_paths": 10, "reranker_threshold": 0})
        pipeline.vector_index = SimpleNamespace(embed_and_update_entities=lambda: None)
        pipeline.hybrid_search = SimpleNamespace(search=lambda q: [{"path_text":"A→B", "evidence_ids":[["c"]]}], last_mode="neo4j_vector")
        from src.retrieval.reranker import Reranker
        pipeline.reranker = Reranker(); pipeline.reranker._model = SimpleNamespace(predict=lambda *a, **kw: [1.0])
        pipeline.client = SimpleNamespace(graph_name="g", run=lambda *a, **kw: [{"chunk_id":"c", "source_doc":"a", "text":"原文", "position":1}])
        pipeline.llm = SimpleNamespace(answer=lambda *a: "第一句。\n第二句没有引用。")
        result = pipeline.ask("问题")
        self.assertEqual(result["retrieval_status"], "citation_missing")
        self.assertFalse(result["claims"][-1]["supported"])

    def test_hybrid_search_degrades_when_embedding_fails(self):
        vector = SimpleNamespace(search_similar_entities=MagicMock(side_effect=RuntimeError("model unavailable")))
        tools = SimpleNamespace(search_entity_by_name=lambda keyword, limit=5: [{"name": "砂岩", "type": "岩石"}], get_n_hop_neighbors=lambda *a, **k: [])
        engine = HybridSearchEngine(SimpleNamespace(graph_name="g"), vector, top_k_entities=2)
        engine.tools = tools
        self.assertEqual(engine.search("砂岩是什么"), [])
        self.assertEqual(engine.last_mode, "keyword_fallback")

    def test_ingestion_blocks_legacy_same_source_with_new_content(self):
        from src.pipeline.ingestion import IngestionPipeline
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            documents = root / "documents" / "legacy"
            documents.mkdir(parents=True)
            (documents / "state.json").write_text(
                json.dumps({"source_doc": "same.md", "text_hash": "old"}), encoding="utf-8"
            )
            settings = SimpleNamespace(
                paths={"extracted_dir": str(root)},
                domain="d.yaml",
                extraction={"chunk_target_tokens": 10, "chunk_min_tokens": 1},
            )
            pipeline = IngestionPipeline.__new__(IngestionPipeline)
            pipeline.settings = settings
            with self.assertRaises(ValueError):
                pipeline._run_document("new", "same.md", "new-id", None, True)


if __name__ == "__main__":
    unittest.main()
