import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from neo4j.exceptions import TransientError

from src.errors import ConflictVersionError, ErrorCode, LLMError, VectorIndexError
from src.extraction.models import Entity, ExtractionResult, Relation
from src.pipeline.ingestion import IngestionPipeline
from src.pipeline.query import QueryPipeline
from src.storage.graph_builder import GraphBuilder
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager


def _make_settings(root: Path, *, model_name: str = "m1", chunk_target: int = 8) -> SimpleNamespace:
    domain_dir = root / "domain"
    domain_dir.mkdir(parents=True, exist_ok=True)
    domain_file = domain_dir / "d.yaml"
    if not domain_file.exists():
        domain_file.write_text("terminology: []\nentity_types: [岩石, 储层类型]\n", encoding="utf-8")
    return SimpleNamespace(
        paths={"extracted_dir": str(root / "extracted"), "domain_config_dir": str(domain_dir)},
        domain="d.yaml",
        extraction={"chunk_target_tokens": chunk_target, "chunk_min_tokens": 1},
        neo4j={"uri": "bolt://localhost:7687", "user": "neo4j", "password": "pw", "graph": "g"},
        embedding={"model_name": model_name, "device": "cpu", "offline_mode": True},
    )


class Module2ManifestAndRecoveryTests(unittest.TestCase):
    def test_manifest_v2_final_state_and_conflict_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)
            pipeline = IngestionPipeline(settings, object())

            class FakeExtractor:
                def __init__(self, *args):
                    pass

                def extract(self, text, cid):
                    return ExtractionResult(
                        entities=[Entity(name="砂岩", type="岩石", chunk_id=cid)],
                        relations=[],
                    )

            fake_client = MagicMock()
            fake_vector = MagicMock()
            fake_vector._dim = 384
            fake_vector.create_index.return_value = True

            text = "砂岩是一种沉积岩。\n\n孔隙度决定储集能力。"
            with (
                patch("src.pipeline.ingestion.SchemaConstrainedExtractor", FakeExtractor),
                patch("src.pipeline.ingestion.Neo4jClient", return_value=fake_client),
                patch("src.pipeline.ingestion.GraphBuilder"),
                patch("src.pipeline.ingestion.VectorIndexManager", return_value=fake_vector),
            ):
                res = pipeline.run_from_texts([text], source_doc="doc.md", document_id="d1", skip_resolution=True)[0]
                self.assertEqual(res["status"], "completed")
                self.assertTrue(res["outputs_checksum"])

                manifest = json.loads((root / "extracted" / "documents" / "d1" / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["schema_version"], "2.0")
                self.assertEqual(manifest["stage"], "published")
                self.assertEqual(manifest["status"], "completed")
                self.assertEqual(manifest["embedding_dimension"], 384)
                self.assertIsNone(manifest["error_code"])
                for st in ("prepared", "extracting", "building", "embedding", "published"):
                    self.assertIn(st, manifest["stage_timestamps"])

                # 改变配置 / embedding 模型 / skip_resolution / domain_config 必须阻断续跑
                changed_model = IngestionPipeline(_make_settings(root, model_name="m2"), object())
                with self.assertRaises(ConflictVersionError) as ctx1:
                    changed_model.run_from_texts([text], source_doc="doc.md", document_id="d1", skip_resolution=True)
                self.assertEqual(ctx1.exception.error_code, ErrorCode.CONFLICT_VERSION_MISMATCH)

                changed_cfg = IngestionPipeline(_make_settings(root, chunk_target=16), object())
                with self.assertRaises(ConflictVersionError):
                    changed_cfg.run_from_texts([text], source_doc="doc.md", document_id="d1", skip_resolution=True)

                with self.assertRaises(ConflictVersionError):
                    pipeline.run_from_texts([text], source_doc="doc.md", document_id="d1", skip_resolution=False)

                (root / "domain" / "d.yaml").write_text("terminology: [砂岩]\n", encoding="utf-8")
                changed_domain = IngestionPipeline(_make_settings(root), object())
                with self.assertRaises(ConflictVersionError):
                    changed_domain.run_from_texts([text], source_doc="doc.md", document_id="d1", skip_resolution=True)

    def test_failed_run_preserves_structured_error_code_in_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pipeline = IngestionPipeline(_make_settings(root), object())

            class FailingExtractor:
                def __init__(self, *args):
                    pass

                def extract(self, text, cid):
                    raise LLMError("429 limited", error_code=ErrorCode.LLM_RATE_LIMIT, retryable=True)

            with patch("src.pipeline.ingestion.SchemaConstrainedExtractor", FailingExtractor):
                with self.assertRaises(LLMError):
                    pipeline.run_from_texts(["测试文本"], source_doc="err.md", document_id="d_err", skip_resolution=True)

            manifest = json.loads((root / "extracted" / "documents" / "d_err" / "manifest.json").read_text(encoding="utf-8"))
            state = json.loads((root / "extracted" / "documents" / "d_err" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["stage"], "failed")
            self.assertEqual(manifest["error_code"], "LLM_RATE_LIMIT")
            self.assertEqual(state["error_code"], "LLM_RATE_LIMIT")

    def test_twenty_random_stage_interruption_recoveries_match_baseline_checksum(self):
        text = "第一段砂岩。\n\n第二段泥岩。\n\n第三段孔隙度。\n\n第四段测井。"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            class DeterministicExtractor:
                def __init__(self, *args):
                    pass

                def extract(self, chunk_text, cid):
                    name = chunk_text[:2]
                    return ExtractionResult(
                        entities=[Entity(name=name, type="概念", chunk_id=cid)],
                        relations=[],
                    )

            def run_once(run_dir: Path, fail_stage: str | None = None):
                settings = _make_settings(run_dir, chunk_target=6)
                pipeline = IngestionPipeline(settings, object())
                fake_client = MagicMock()
                fake_vector = MagicMock()
                fake_vector._dim = 384
                fake_vector.create_index.return_value = True

                extract_count = 0

                class FaultyExtractor(DeterministicExtractor):
                    def extract(self, chunk_text, cid):
                        nonlocal extract_count
                        extract_count += 1
                        if fail_stage == "extracting" and extract_count == 2:
                            raise RuntimeError("injected extracting crash")
                        return super().extract(chunk_text, cid)

                def on_progress(stage, done, total):
                    if fail_stage and stage == fail_stage and fail_stage != "extracting":
                        raise RuntimeError(f"injected crash at {stage}")

                with (
                    patch("src.pipeline.ingestion.SchemaConstrainedExtractor", FaultyExtractor),
                    patch("src.pipeline.ingestion.Neo4jClient", return_value=fake_client),
                    patch("src.pipeline.ingestion.GraphBuilder"),
                    patch("src.pipeline.ingestion.VectorIndexManager", return_value=fake_vector),
                ):
                    return pipeline.run_from_texts(
                        [text],
                        source_doc="rec.md",
                        document_id="doc_rec",
                        skip_resolution=True,
                        progress=on_progress,
                    )[0]

            baseline = run_once(root / "baseline", fail_stage=None)
            rng = random.Random(20261126)
            stages = ("extracting", "building", "embedding", "publishing")

            for i in range(20):
                case_dir = root / f"case_{i}"
                target_stage = rng.choice(stages)
                with self.assertRaises(RuntimeError):
                    run_once(case_dir, fail_stage=target_stage)
                recovered = run_once(case_dir, fail_stage=None)
                self.assertEqual(recovered["outputs_checksum"], baseline["outputs_checksum"])
                self.assertEqual(recovered["status"], "completed")


class Module2StorageAndIndexContractTests(unittest.TestCase):
    def test_entity_id_primary_key_allows_same_name_different_types(self):
        client = SimpleNamespace(
            graph_name="g",
            run=MagicMock(return_value=[]),
            execute_write_batch=MagicMock(),
        )
        builder = GraphBuilder(client)
        entities = [
            {"name": "砂岩", "type": "岩石", "description": "沉积岩", "aliases": [], "chunk_id": "c1"},
            {"name": "砂岩", "type": "储层类型", "description": "有效储层", "aliases": [], "chunk_id": "c1"},
        ]
        relations = [
            {"source": "砂岩", "target": "砂岩", "relation_type": "属于", "evidence": "e", "chunk_id": "c1"}
        ]
        chunks = [{"chunk_id": "c1", "text": "t", "source_doc": "s", "document_id": "d", "position": 1}]
        builder.write_document(chunks, entities, relations)

        stmts = client.execute_write_batch.call_args.args[0]
        entity_stmt = [s for s in stmts if "MERGE (e:Entity" in s[0]][0]
        self.assertIn("entity_id: item.entity_id", entity_stmt[0])
        batch_entities = entity_stmt[1]["batch"]
        self.assertEqual(len(batch_entities), 2)
        self.assertNotEqual(batch_entities[0]["entity_id"], batch_entities[1]["entity_id"])

        edge_stmt = [s for s in stmts if "MERGE (e)-[:APPEARS_IN]->(c)" in s[0]][0]
        self.assertIn("e:Entity {entity_id: item.entity_id", edge_stmt[0])

        rel_stmt = [s for s in stmts if "MERGE (src)-[r:RELATES" in s[0]][0]
        self.assertIn("src:Entity {entity_id: item.source_entity_id", rel_stmt[0])
        self.assertIn("tgt:Entity {entity_id: item.target_entity_id", rel_stmt[0])

    def test_neo4j_init_schema_drops_legacy_name_constraint_and_retries_transient_error(self):
        executed = []
        client = Neo4jClient.__new__(Neo4jClient)
        client.graph_name = "g"
        client.transaction_timeout = 10.0
        client.max_retries = 2
        client.migrate_entity_ids = MagicMock()
        client.run = lambda cypher, params=None: executed.append(cypher) or []
        client.init_schema()

        self.assertTrue(any("DROP CONSTRAINT entity_name_graph IF EXISTS" in c for c in executed))
        self.assertTrue(any("entity_id_graph" in c for c in executed))
        self.assertFalse(any("CREATE CONSTRAINT entity_name_graph" in c for c in executed))

        # TransientError 重试验证
        attempts = {"n": 0}

        class FakeSession:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute_write(self, work):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise TransientError("deadlock")
                return None

        client.session = lambda: FakeSession()
        with patch("src.storage.neo4j_client.time.sleep"):
            client.execute_write("RETURN 1", {})
        self.assertEqual(attempts["n"], 2)

    def test_vector_index_version_isolation_and_nan_rejection_and_query_dim_gate(self):
        client = SimpleNamespace(
            graph_name="g",
            run=MagicMock(return_value=[{"entity_id": "eid1", "name": "砂岩", "type": "岩石", "description": "沉积岩"}]),
            execute_write=MagicMock(),
        )
        manager = VectorIndexManager(
            client,
            model_name="models/paraphrase-multilingual-MiniLM-L12-v2",
            versioned_index=True,
        )
        manager._dim = 384
        self.assertEqual(manager.active_index_name, "entity_vec_paraphrase_multilingual_minilm_l12_v2_384")

        manager._model = SimpleNamespace(encode=lambda *a, **kw: np.array([[np.nan] * 384], dtype=np.float32))
        with self.assertRaises(VectorIndexError) as ctx:
            manager.embed_and_update_entities()
        self.assertEqual(ctx.exception.error_code, ErrorCode.INDEX_DIMENSION_MISMATCH)

        # QueryPipeline Step 0 维度不匹配拦截
        qp = QueryPipeline.__new__(QueryPipeline)
        qp.vector_index = VectorIndexManager(SimpleNamespace(graph_name="g"), model_name="m")
        qp.vector_index._dim = 384
        qp.vector_index.get_index_info = lambda: {"state": "ONLINE", "options": {"vector.dimensions": 768}}
        res = qp.ask("砂岩是什么？")
        self.assertEqual(res["error_code"], ErrorCode.INDEX_DIMENSION_MISMATCH.value)
        self.assertEqual(res["retrieval_status"], ErrorCode.INDEX_DIMENSION_MISMATCH.value)


if __name__ == "__main__":
    unittest.main()
