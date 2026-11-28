import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.extraction.boundary_defender import BoundaryDefender
from src.extraction.chunker import SmartChunker
from src.extraction.llm_extractor import SchemaConstrainedExtractor, collect_candidate_terms
from src.extraction.models import Entity, ExtractionResult
from src.pipeline.ingestion import IngestionPipeline
from src.storage.graph_builder import GraphBuilder
from src.utils.pdf_ocr_extract import process_pdf


class Module3ChunkerAndSpanTests(unittest.TestCase):
    def test_real_tokenizer_and_zero_overflow_on_punctuation_free_and_table_text(self):
        chunker = SmartChunker(target_tokens=30, min_tokens=10)
        # 无标点长中文文本
        no_punct = "砂岩储层有效孔隙度渗透率测井解释标准" * 15
        chunks = chunker.chunk(no_punct, source_doc="doc.md")
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c.token_count <= 30 for c in chunks))
        self.assertTrue(all(chunker.count_tokens(c.text) == c.token_count for c in chunks))

        # 超大 Markdown 表格必须按行切分并在每个分片保留表头（同时绝不超 target_tokens）
        table_lines = ["| 岩性 | 孔隙度 | 结论 |", "| --- | --- | --- |"]
        for i in range(12):
            table_lines.append(f"| 细砂岩样本{i} | {10 + i}% | 有效储层 |")
        tbl_text = "\n".join(table_lines)
        tbl_chunks = SmartChunker(target_tokens=60, min_tokens=10).chunk(tbl_text, source_doc="tbl.md")
        self.assertGreater(len(tbl_chunks), 1)
        for c in tbl_chunks:
            self.assertTrue(c.contains_table)
            self.assertLessEqual(c.token_count, 60)
            self.assertTrue(c.text.startswith("| 岩性 | 孔隙度 | 结论 |\n| --- | --- | --- |"))

        # 极端小上限表格也必须保证严格不超限
        strict_tbl_chunks = SmartChunker(target_tokens=40, min_tokens=10).chunk(tbl_text, source_doc="tbl_strict.md")
        self.assertTrue(all(c.token_count <= 40 for c in strict_tbl_chunks))

    def test_hierarchical_contextual_chunks_preserve_offsets_and_breadcrumbs(self):
        doc = (
            "# 储层评价规范\n\n"
            "## 3.2 砂岩孔隙度标准\n\n"
            "细砂岩有效孔隙度通常大于等于12%。\n\n"
            "当含水饱和度小于40%时，可判定为Ⅰ类有效储层。\n\n"
            "## 3.3 泥岩特征\n\n"
            "泥岩自然伽马值偏高，通常作为盖层而非有效储层。"
        )
        chunker = SmartChunker(target_tokens=120, min_tokens=20)
        parents, children = chunker.chunk_hierarchical(
            doc, source_doc="测井规范.md", child_target_tokens=35, child_overlap_tokens=10
        )
        self.assertGreaterEqual(len(parents), 1)
        self.assertGreaterEqual(len(children), len(parents))
        parent_ids = {p.chunk_id for p in parents}
        for p in parents:
            self.assertEqual(p.level, "parent")
            self.assertEqual(doc[p.char_start:p.char_end], p.text)
            self.assertIn("文档: 测井规范.md", p.contextual_text)
        for ch in children:
            self.assertEqual(ch.level, "child")
            self.assertIn(ch.parent_chunk_id, parent_ids)
            self.assertEqual(doc[ch.char_start:ch.char_end], ch.text)
            self.assertIn("章节:", ch.contextual_text)

    def test_boundary_defender_span_mapping_and_zero_loss_roundtrip(self):
        defender = BoundaryDefender(["核磁共振", "核磁共振测井", "NMR"])
        original = "在ＮＭＲ分析中，【核磁共振】和核磁共振测井结果一致。"
        view, spans = defender.render_view(original)
        # 长术语优先，已带【】的跳过，全角 ＮＭＲ 通过 NFKC 命中
        self.assertEqual([s["term"] for s in spans], ["ＮＭＲ", "核磁共振测井"])
        restored = BoundaryDefender.restore_text(view, spans)
        self.assertEqual(restored, original)
        self.assertEqual(original[spans[0]["start"]:spans[0]["end"]], "ＮＭＲ")
        self.assertEqual(original[spans[1]["start"]:spans[1]["end"]], "核磁共振测井")


class Module3HyperFactAndEDCExtractorTests(unittest.TestCase):
    def test_hyperfact_qualifiers_and_strict_schema_enforcement(self):
        raw = {
            "entities": [
                {"name": "细砂岩", "type": "岩石", "description": "碎屑岩", "context_definition": "储集层岩石"},
                {"name": "有效储层", "type": "储层类型", "description": "含油气储层", "context_definition": "评价等级"},
                {"name": "孔隙度", "type": "参数", "description": "物性指标", "context_definition": "有效孔隙度"},
            ],
            "facts": [
                {
                    "statement": "温度>120℃且孔隙度>=12%时细砂岩属于有效储层",
                    "entities": ["细砂岩", "有效储层", "孔隙度", "不存在实体"],
                    "qualifiers": {"温度": ">120℃", "孔隙度": ">=12%"},
                    "evidence": "原文第1句",
                }
            ],
            "relations": [
                {"source": "细砂岩", "target": "有效储层", "relation_type": "属于", "qualifiers": {"孔隙度": ">=12%"}},
                {"source": "孔隙度", "target": "细砂岩", "relation_type": "属于"},  # 违反 relation_schemas 主宾类型
                {"source": "细砂岩", "target": "有效储层", "relation_type": "自由发明关系"},  # allow_free=False 拦截
                {"source": "细砂岩", "target": "幽灵节点", "relation_type": "属于"},  # 端点不闭合拦截
            ],
        }
        fake_llm = SimpleNamespace(extract_entities=lambda *a, **k: raw)
        extractor = SchemaConstrainedExtractor(
            fake_llm,
            BoundaryDefender([]),
            ["岩石", "储层类型", "参数"],
            ["属于"],
            allow_free_relations=False,
            relation_schemas=[{"relation_type": "属于", "source_types": ["岩石"], "target_types": ["储层类型"]}],
        )
        res = extractor.extract("测试文本", "c1", section_path="3.2 储层评价", source_doc="spec.md")
        self.assertEqual(len(res.facts), 1)
        self.assertEqual(res.facts[0].qualifiers["孔隙度"], ">=12%")
        self.assertEqual(res.facts[0].entities, ["细砂岩", "有效储层", "孔隙度"])
        self.assertEqual(len(res.relations), 1)
        self.assertEqual(res.relations[0].relation_type, "属于")
        self.assertEqual(res.entities[0].context_definition, "储集层岩石")

    def test_legacy_relations_synthesize_facts_and_candidate_terms_collected(self):
        raw = {
            "entities": [
                {"name": "砂岩", "type": "岩石"},
                {"name": "有效储层", "type": "储层类型"},
            ],
            "relations": [{"source": "砂岩", "target": "有效储层", "relation_type": "属于", "evidence": "e"}],
        }
        fake_llm = SimpleNamespace(extract_entities=lambda *a, **k: raw)
        extractor = SchemaConstrainedExtractor(fake_llm, BoundaryDefender([]), ["岩石"], ["属于"], True)
        r1 = extractor.extract("砂岩属于有效储层", "c1")
        r2 = extractor.extract("砂岩属于有效储层", "c2")
        self.assertEqual(len(r1.facts), 1)
        self.assertIn("砂岩 属于 有效储层", r1.facts[0].statement)
        candidates = collect_candidate_terms([r1, r2], existing_terms={"砂岩"}, min_freq=2)
        self.assertEqual([c["term"] for c in candidates], ["有效储层"])
        self.assertEqual(candidates[0]["status"], "pending_review")


class Module3PipelineConcurrencyAndGraphStorageTests(unittest.TestCase):
    def test_concurrent_ingestion_writes_hyperfacts_and_child_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            domain_dir = root / "domain"
            domain_dir.mkdir(parents=True)
            (domain_dir / "d.yaml").write_text("terminology: [砂岩]\nentity_types: [岩石, 储层]\n", encoding="utf-8")
            settings = SimpleNamespace(
                paths={"extracted_dir": str(root / "extracted"), "domain_config_dir": str(domain_dir)},
                domain="d.yaml",
                extraction={"chunk_target_tokens": 12, "chunk_min_tokens": 1, "max_concurrent": 3},
                neo4j={"uri": "bolt://localhost:7687", "user": "neo4j", "password": "pw", "graph": "g"},
                embedding={"model_name": "m", "device": "cpu", "offline_mode": True},
            )
            threads_seen = set()
            lock = threading.Lock()

            class ConcurrentLLM:
                def extract_entities(self, prompt, chunk_id="", chunk_preview=""):
                    with lock:
                        threads_seen.add(threading.get_ident())
                    time.sleep(0.03)
                    return {
                        "entities": [
                            {"name": "砂岩", "type": "岩石"},
                            {"name": "有效储层", "type": "储层"},
                        ],
                        "facts": [
                            {
                                "statement": f"砂岩构成有效储层_{chunk_id}",
                                "entities": ["砂岩", "有效储层"],
                                "qualifiers": {"孔隙度": ">=12%"},
                            }
                        ],
                        "relations": [],
                    }

            captured_batches = []
            fake_client = SimpleNamespace(
                graph_name="g",
                init_schema=MagicMock(),
                run=MagicMock(return_value=[]),
                execute_write_batch=lambda stmts: captured_batches.append(stmts),
                close=MagicMock(),
            )
            fake_vector = MagicMock()
            fake_vector._dim = 384
            fake_vector.create_index.return_value = True

            doc = "第一段砂岩孔隙度大于12%。\n\n第二段泥岩致密不储油。\n\n第三段核磁共振测井解释。"
            pipeline = IngestionPipeline(settings, ConcurrentLLM())
            with (
                patch("src.pipeline.ingestion.Neo4jClient", return_value=fake_client),
                patch("src.pipeline.ingestion.VectorIndexManager", return_value=fake_vector),
            ):
                res = pipeline.run_from_texts([doc], source_doc="concurrent.md", document_id="doc_c", skip_resolution=True)[0]

            self.assertGreaterEqual(res["chunks"], 3)
            self.assertEqual(res["facts"], res["chunks"])
            self.assertGreater(len(threads_seen), 1)
            self.assertTrue((root / "extracted" / "documents" / "doc_c" / "candidate_terms.json").exists())

            stmts_cypher = "\n".join(cypher for cypher, _ in captured_batches[0])
            self.assertIn("MERGE (f:Fact {fact_id: item.fact_id", stmts_cypher)
            self.assertIn("MERGE (f)-[:FROM_CHUNK]->(c)", stmts_cypher)
            self.assertIn("MERGE (f)-[:INVOLVES]->(e)", stmts_cypher)
            self.assertIn("MERGE (child)-[:CHILD_OF]->(parent)", stmts_cypher)

    def test_ocr_closes_document_on_timeout_and_records_quality_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "sample.pdf"
            pdf.write_bytes(b"placeholder")
            closed = {"done": False}

            class FakeDoc:
                page_count = 2

                def __len__(self):
                    return 2

                def __getitem__(self, idx):
                    return idx

                def close(self):
                    closed["done"] = True

            image = SimpleNamespace(save=lambda *a, **k: None)
            with (
                patch("fitz.open", return_value=FakeDoc()),
                patch("src.utils.pdf_ocr_extract._render_page_to_image", return_value=image),
                patch("pytesseract.image_to_string", side_effect=RuntimeError("timeout")),
            ):
                with self.assertRaises(RuntimeError):
                    process_pdf(pdf, root / "out1", 150, "eng", None, False)
            self.assertTrue(closed["done"])

            closed["done"] = False
            with (
                patch("fitz.open", return_value=FakeDoc()),
                patch("src.utils.pdf_ocr_extract._render_page_to_image", return_value=image),
                patch("pytesseract.image_to_string", side_effect=["砂岩有效储层", "   "]),
            ):
                process_pdf(pdf, root / "out2", 150, "eng", None, False)
            self.assertTrue(closed["done"])
            manifest = json.loads((root / "out2" / "output.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["quality"]["total_pages"], 2)
            self.assertEqual(manifest["quality"]["empty_pages"], 1)
            self.assertEqual(manifest["quality"]["empty_page_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
