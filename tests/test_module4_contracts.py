import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.errors import ErrorCode
from src.pipeline.conversation import ConversationManager
from src.pipeline.query import QueryPipeline
from src.retrieval.bm25 import BM25Index, tokenize_mixed_zh_en
from src.retrieval.hybrid_search import HybridSearchEngine, reciprocal_rank_fusion
from src.retrieval.ppr_engine import PersonalizedPageRankEngine, RecognitionMemoryFilter
from src.retrieval.reranker import Reranker


class Module4BM25AndRRFTests(unittest.TestCase):
    def test_mixed_zh_en_bm25_matches_technical_codes_and_numbers(self):
        docs = [
            {"id": "c_target", "text": "在35MPa高压防喷器试验中，API-13B规范要求NMR孔隙度>=12%。"},
            {"id": "c_noise1", "text": "常规砂岩沉积特征分析报告，未涉及压力测试参数。"},
            {"id": "c_noise2", "text": "测井仪器日常保养与运输安全操作手册。"},
        ]
        bm25 = BM25Index().fit(docs, text_key="text", id_key="id")
        hits = bm25.search("35MPa NMR API-13B 孔隙度", top_k=3)
        self.assertEqual(hits[0]["id"], "c_target")
        self.assertGreater(hits[0]["bm25_score"], 0)
        self.assertIn("api-13b", tokenize_mixed_zh_en("API-13B"))

    def test_rrf_boosts_consensus_across_dense_and_bm25(self):
        dense = ["c2", "c_both", "c3"]
        sparse = ["c4", "c_both", "c5"]
        scores = reciprocal_rank_fusion([dense, sparse], k=60)
        ranked = sorted(scores.keys(), key=scores.get, reverse=True)
        self.assertEqual(ranked[0], "c_both")


class Module4PPRAndRecognitionMemoryTests(unittest.TestCase):
    def test_ppr_3hop_synonym_bridge_and_50_edge_hub_noise_resistance(self):
        edges = [
            # 3-hop 因果与同义桥接：fact_seed -> ent_nmr -(SYNONYM_OF)-> ent_heci -> fact_target -> chunk_gold
            ("fact:f_seed", "entity:nmr", 1.0),
            ("entity:nmr", "entity:heci", 0.95),
            ("entity:heci", "fact:f_target", 1.0),
            ("fact:f_target", "chunk:gold", 1.2),
            # 枢纽节点 ent_hub（如“测井”）挂载 50 条无关噪音边，检验度归一化抗噪
            ("entity:nmr", "entity:hub", 0.5),
        ]
        for i in range(50):
            edges.append(("entity:hub", f"chunk:noise_{i}", 1.0))

        engine = PersonalizedPageRankEngine().build_from_edges(edges, bidirectional=True)
        started = time.perf_counter()
        scores = engine.run_ppr({"fact:f_seed": 1.0}, damping=0.65)
        elapsed_ms = (time.perf_counter() - started) * 1000

        chunk_scores = {k: v for k, v in scores.items() if k.startswith("chunk:")}
        ranked_chunks = sorted(chunk_scores.keys(), key=chunk_scores.get, reverse=True)
        self.assertEqual(ranked_chunks[0], "chunk:gold")
        self.assertGreater(chunk_scores["chunk:gold"], chunk_scores["chunk:noise_0"] * 3.0)
        self.assertLess(elapsed_ms, 50.0)

    def test_recognition_memory_filter_drops_noisy_facts(self):
        candidates = [
            {"fact_id": "f_true", "statement": "细砂岩在有效孔隙度>=12%时属于Ⅰ类有效储层", "rrf_score": 0.032},
            {"fact_id": "f_noise", "statement": "办公室砂岩装饰材料采购报价单", "rrf_score": 0.008},
        ]
        reranker = Reranker()
        reranker._model = SimpleNamespace(predict=lambda pairs, **kw: [3.0, -4.0])
        kept = RecognitionMemoryFilter().filter_facts("细砂岩有效储层标准", candidates, reranker=reranker)
        self.assertEqual([c["fact_id"] for c in kept], ["f_true"])

    def test_polysemy_isolation_via_fact_and_chunk_context(self):
        edges = [
            ("fact:f_oil", "entity:sat_oil", 1.0),
            ("fact:f_oil", "entity:sandstone", 1.0),
            ("fact:f_oil", "chunk:oil_reservoir", 1.2),
            ("fact:f_water", "entity:sat_water", 1.0),
            ("fact:f_water", "entity:mudstone", 1.0),
            ("fact:f_water", "chunk:water_flood", 1.2),
        ]
        engine = PersonalizedPageRankEngine().build_from_edges(edges, bidirectional=True)
        scores = engine.run_ppr({"fact:f_oil": 1.0, "entity:sandstone": 0.8})
        self.assertGreater(scores.get("chunk:oil_reservoir", 0), scores.get("chunk:water_flood", 0) * 10.0)


class Module4QueryAndConversationGoldenTests(unittest.TestCase):
    def test_query_pipeline_is_strictly_readonly_and_supports_paragraph_citations(self):
        qp = QueryPipeline.__new__(QueryPipeline)
        qp.settings = SimpleNamespace(retrieval={"top_n_paths": 5, "reranker_threshold": None})
        qp.vector_index = SimpleNamespace(
            get_index_info=lambda: {"state": "ONLINE", "options": {"vector.dimensions": 384}},
            _dim=384,
            _index_dimension=lambda opts: opts.get("vector.dimensions"),
            embed_and_update_entities=MagicMock(side_effect=AssertionError("读路径禁止调用写库 embed")),
        )
        qp.hybrid_search = SimpleNamespace(
            search=lambda q, **kw: [
                {
                    "path_text": "细砂岩有效孔隙度>=12%时属于Ⅰ类有效储层",
                    "evidence_text": "[文档: 规范.md | 章节: 3.2]\n细砂岩有效孔隙度>=12%时属于Ⅰ类有效储层。",
                    "evidence_ids": [["c_gold"]],
                    "retrieval_source": "hipporag2_ppr",
                    "vector_score": 0.9,
                }
            ],
            last_mode="hipporag2_ppr",
        )
        qp.reranker = Reranker()
        qp.reranker._model = SimpleNamespace(predict=lambda pairs, **kw: [2.5])
        qp.client = SimpleNamespace(
            graph_name="g",
            run=lambda *a, **kw: [
                {"chunk_id": "c_gold", "source_doc": "规范.md", "contextual_text": "[规范] 细砂岩有效孔隙度>=12%。", "text": "细砂岩有效孔隙度>=12%。", "position": 1}
            ],
        )

        # 1. 段尾集中引用应被宽容放行（不再误杀）
        qp.llm = SimpleNamespace(answer=lambda ctx, q: "首先看岩性条件。其次有效孔隙度需大于等于12%[c_gold]。")
        ok_res = qp.ask("细砂岩有效储层标准是什么？")
        self.assertEqual(ok_res["retrieval_status"], "ok")
        self.assertFalse(ok_res["reranker_degraded"])
        qp.vector_index.embed_and_update_entities.assert_not_called()

        # 2. 编造未知引用 ID 必须拦截
        qp.llm = SimpleNamespace(answer=lambda ctx, q: "有效孔隙度需大于等于12%[fake_id]。")
        bad_res = qp.ask("细砂岩有效储层标准是什么？")
        self.assertEqual(bad_res["error_code"], ErrorCode.CITATION_MISSING.value)

        # 3. 缺引用段落必须拦截
        qp.llm = SimpleNamespace(answer=lambda ctx, q: "第一段有引用[c_gold]。\n第二段没有引用。")
        miss_res = qp.ask("细砂岩有效储层标准是什么？")
        self.assertEqual(miss_res["error_code"], ErrorCode.CITATION_MISSING.value)

    def test_conversation_blocks_false_pronoun_replacement_and_rewrites_safely(self):
        conv = ConversationManager()
        conv.add_turn("砂岩是什么？", "砂岩是有效储层。[c1]", ["砂岩"])
        # 绝不能将“其它”改写为“砂岩他”或将“应该”改写为“应砂岩”
        self.assertEqual(conv.resolve_pronouns("其它岩石应该怎么判断？"), "其它岩石应该怎么判断？")
        self.assertEqual(conv.resolve_pronouns("其中包含哪些矿物？"), "其中包含哪些矿物？")
        # 真实独立指代应准确替换
        self.assertEqual(conv.resolve_pronouns("它有什么测井特征？"), "砂岩有什么测井特征？")

        # 测试 LLM 改写及失败降级回退
        fake_llm = SimpleNamespace(
            chat=lambda msgs, **kw: '{"rewritten_query": "砂岩与泥岩的孔隙度对比有何区别？", "intent": "global"}'
        )
        rw = conv.rewrite_query("它们对比有什么区别？", llm=fake_llm)
        self.assertTrue(rw["used_llm"])
        self.assertEqual(rw["intent"], "global")
        self.assertIn("砂岩", rw["rewritten_query"])

        broken_llm = SimpleNamespace(chat=MagicMock(side_effect=RuntimeError("llm down")))
        fb = conv.rewrite_query("它有什么特征？", llm=broken_llm)
        self.assertFalse(fb["used_llm"])
        self.assertEqual(fb["rewritten_query"], "砂岩有什么特征？")


if __name__ == "__main__":
    unittest.main()
