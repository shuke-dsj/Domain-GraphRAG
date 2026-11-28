import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import src.web.app as web


class Batch2WebContractTests(unittest.TestCase):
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

    def test_graph_overview_and_node_hyperfacts(self):
        class FakeClient:
            graph_name = "petroleum"

            def run(self, cypher, params=None):
                if "ORDER BY e.name LIMIT 80" in cypher:
                    return [
                        {
                            "entity_id": "ent_nmr",
                            "name": "NMR",
                            "type": "测井曲线",
                            "canonical_type": "测井曲线",
                            "context_definition": "核磁共振测井方法",
                            "description": "流体评价",
                        }
                    ]
                if "type(r) IN ['RELATES', 'IS_A', 'SYNONYM_OF']" in cypher:
                    return [
                        {
                            "source_entity_id": "ent_nmr",
                            "target_entity_id": "ent_syn",
                            "source": "NMR",
                            "target": "核磁共振测井",
                            "label": "SYNONYM_OF",
                            "edge_kind": "SYNONYM_OF",
                            "weight": 0.92,
                            "confidence": 0.92,
                            "run_id": "run_001",
                        }
                    ]
                if "APPEARS_IN" in cypher:
                    return [
                        {
                            "entity_id": "ent_nmr",
                            "name": "NMR",
                            "type": "测井曲线",
                            "canonical_type": "测井曲线",
                            "context_definition": "区分束缚与可动流体",
                            "description": "核磁共振测井",
                            "aliases": ["核磁测井"],
                            "sources": [{"chunk_id": "c_01", "source_doc": "spec.md", "text": "原文", "position": 0}],
                        }
                    ]
                if "MATCH (f:Fact" in cypher:
                    return [
                        {
                            "fact_id": "f_01",
                            "statement": "砂岩 T2 截止值通常为 33ms",
                            "qualifiers_json": json.dumps({"T2截止值": "33ms", "岩性": "砂岩"}, ensure_ascii=False),
                            "chunk_id": "c_01",
                        }
                    ]
                return []

        with patch.object(web, "get_neo4j_client", return_value=FakeClient()):
            ov = self.client.get("/api/graph/overview").json()
            self.assertEqual(ov["nodes"][0]["canonical_type"], "测井曲线")
            self.assertEqual(ov["edges"][0]["edge_kind"], "SYNONYM_OF")
            self.assertEqual(ov["edges"][0]["weight"], 0.92)
            self.assertEqual(ov["edges"][0]["run_id"], "run_001")

            nd = self.client.get("/api/graph/node?entity_id=ent_nmr").json()
            self.assertEqual(nd["context_definition"], "区分束缚与可动流体")
            self.assertEqual(len(nd["hyperfacts"]), 1)
            self.assertEqual(nd["hyperfacts"][0]["qualifiers"]["T2截止值"], "33ms")

            # Legacy node without e.entity_id (fallback entity_id=name)
            legacy = self.client.get("/api/graph/node?entity_id=NMR&name=NMR").json()
            self.assertEqual(legacy["name"], "NMR")

    def test_graph_shortest_path_and_depth_contract(self):
        class FakeClient:
            graph_name = "petroleum"

            def run(self, cypher, params=None):
                if "shortestPath" in cypher:
                    if params.get("a") == "孤立点":
                        return []
                    return [
                        {
                            "path_nodes": ["NMR", "T2截止值", "砂岩"],
                            "path_entity_ids": ["e1", "e2", "e3"],
                            "edge_types": ["MEASURES", "APPLIES_TO"],
                            "path_length": 2,
                        }
                    ]
                if "MATCH (e:Entity" in cypher and "APPEARS_IN" in cypher:
                    return [{"chunk_id": "c_10", "source_doc": "manual.md", "text": "路径原文", "position": 1}]
                if "{type: $type" in cypher:
                    return [{"entity_id": "e1", "name": "NMR", "description": "desc"}]
                return []

        with patch.object(web, "get_neo4j_client", return_value=FakeClient()):
            found = self.client.get("/api/graph/path?source_name=NMR&target_name=砂岩&max_depth=4").json()
            self.assertTrue(found["found"])
            self.assertEqual(found["path"]["path_length"], 2)
            self.assertEqual(len(found["sources"]), 1)

            miss = self.client.get("/api/graph/path?source_name=孤立点&target_name=砂岩").json()
            self.assertFalse(miss["found"])
            self.assertIsNone(miss["path"])

            by_type = self.client.get("/api/graph?entity_type=测井曲线&depth=2").json()
            self.assertEqual(by_type["depth"], 2)
            self.assertEqual(by_type["entities"][0]["entity_id"], "e1")

    def test_governance_overview_review_and_rollback(self):
        doc_dir = Path(self.tmp.name) / "extracted_gov" / "documents" / "doc_1"
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / "resolution_review_queue.json").write_text(
            json.dumps(
                [
                    {
                        "entity_a": "砂岩",
                        "entity_b": "中细砂岩",
                        "entity_type": "岩性",
                        "vec_sim": 0.79,
                        "lex_sim": 0.61,
                        "reason": "命中灰区",
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (doc_dir / "polysemy_alerts.json").write_text(
            json.dumps([{"name": "GR", "type_a": "测井曲线", "type_b": "参数", "similarity": 0.31}], ensure_ascii=False),
            encoding="utf-8",
        )
        (doc_dir / "candidate_terms.json").write_text(
            json.dumps([{"term": "孔隙度下限", "count": 5}, "渗透率下限"], ensure_ascii=False),
            encoding="utf-8",
        )

        class FakeClient:
            graph_name = "petroleum"
            written_runs = []

            def run(self, cypher, params=None):
                if "type(r) IN ['SYNONYM_OF', 'IS_A']" in cypher and "RETURN coalesce" in cypher:
                    return [
                        {
                            "source_entity_id": "e1",
                            "source_name": "NMR",
                            "target_entity_id": "e2",
                            "target_name": "核磁共振",
                            "relation_kind": "SYNONYM_OF",
                            "score": 0.91,
                            "method": "dict",
                            "run_id": "run_test_01",
                        }
                    ]
                if "DELETE r RETURN count(*) AS deleted" in cypher:
                    return [{"deleted": 1}]
                return []

            def execute_write_batch(self, statements):
                for _cypher, p in statements:
                    self.written_runs.append(p.get("run_id"))

        fake_client = FakeClient()
        with (
            patch.object(web, "ROOT", Path(self.tmp.name)),
            patch.dict(web.settings.paths, {"extracted_dir": "extracted_gov"}),
            patch.object(web, "get_neo4j_client", return_value=fake_client),
        ):
            ov = self.client.get("/api/governance/overview").json()
            self.assertEqual(len(ov["batches"]), 1)
            self.assertEqual(ov["batches"][0]["run_id"], "run_test_01")
            self.assertEqual(len(ov["review_queue"]), 1)
            self.assertEqual(len(ov["polysemy_alerts"]), 1)
            self.assertEqual(ov["candidate_terms"][0]["term"], "孔隙度下限")

            rev = self.client.post(
                "/api/governance/review",
                json={"source_entity_id": "e_a", "target_entity_id": "e_b", "action": "approve"},
            ).json()
            self.assertEqual(rev["status"], "approved")
            self.assertTrue(rev["run_id"].startswith("manual_"))
            self.assertIn(rev["run_id"], fake_client.written_runs)

            rb = self.client.post("/api/synonyms/rollback", json={"run_id": "run_test_01"}).json()
            self.assertTrue(rb["rolled_back"])
            self.assertEqual(rb["deleted_edges"], 1)


if __name__ == "__main__":
    unittest.main()
