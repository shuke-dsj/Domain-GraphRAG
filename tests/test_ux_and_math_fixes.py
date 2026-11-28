import unittest

from src.extraction.llm_extractor import _is_noise_symbol_entity
from src.pipeline.query import QueryPipeline
from src.retrieval.reranker import Reranker


class UxAndMathFixTests(unittest.TestCase):
    def test_verify_citations_allows_colon_leadin_and_headings_but_blocks_forged_id(self):
        cited_ids = {"0c047b03e0d2", "a4ebc79b5bfc"}
        answer = (
            "### 工业阀门选型总结\n\n"
            "水电站中压或低压气系统管道常选用截止阀，因为其密封性与方向性较强[a4ebc79b5bfc]。\n\n"
            "关于其他行业的阀门选用，原文明确列出：\n"
            "1. 冶金炼钢行业主要选用金属密封球阀、蝶阀和四通换向阀[0c047b03e0d2]。"
        )
        ok, claims = QueryPipeline._verify_citations(answer, cited_ids)
        self.assertTrue(ok, f"Expected pass, got claims={claims}")
        self.assertTrue(any(c.get("structural") for c in claims))

        forged = "水电站选用截止阀[fake_chunk_999]。"
        ok_bad, _ = QueryPipeline._verify_citations(forged, cited_ids)
        self.assertFalse(ok_bad)

    def test_verify_faithfulness_allows_structural_abstention_and_table_unit_split(self):
        sources_by_id = {
            "d1f": {
                "chunk_id": "d1f",
                "text": "| Industry | Valve | Max Delta P (MPa) |\n|---|---|---|\n| Hydropower Gas Pipe | Globe Valve | 4.0 |",
            },
            "0c0": {
                "chunk_id": "0c0",
                "text": "冶金炼钢行业主要用金属密封球阀、蝶阀。海洋平台用关断球阀。",
            },
        }
        answer = (
            "水电站中压气系统原文未说明具体选用原因[d1f]。\n"
            "水电气管道采用强密封截止阀，最大压差为4.0 MPa[d1f]。\n\n"
            "关于其他行业主要选用的阀门类型：\n"
            "1. 冶金炼钢行业用金属密封球阀和蝶阀[0c0]。"
        )
        ok_cite, claims = QueryPipeline._verify_citations(answer, set(sources_by_id.keys()))
        self.assertTrue(ok_cite)
        ok_faith, checked = QueryPipeline._verify_faithfulness(claims, sources_by_id)
        self.assertTrue(ok_faith, f"Unexpected faithfulness failure: {checked}")

        # Fabricated numeric threshold must still be rejected
        bad_claims = [{"text": "最大压差为99.9 MPa", "citation_ids": ["d1f"], "supported": True}]
        ok_bad, _ = QueryPipeline._verify_faithfulness(bad_claims, sources_by_id)
        self.assertFalse(ok_bad)

    def test_noise_symbol_entity_filter_keeps_meaningful_and_drops_isolated_vars(self):
        self.assertTrue(_is_noise_symbol_entity("A"))
        self.assertTrue(_is_noise_symbol_entity("C"))
        self.assertTrue(_is_noise_symbol_entity("ζ"))
        self.assertTrue(_is_noise_symbol_entity("θ"))
        self.assertTrue(_is_noise_symbol_entity("公式(1-13)"))
        self.assertTrue(_is_noise_symbol_entity("表1-18"))
        self.assertTrue(_is_noise_symbol_entity("$\\Delta p$"))

        self.assertFalse(_is_noise_symbol_entity("流阻系数(ζ)"))
        self.assertFalse(_is_noise_symbol_entity("表1-18 各类阀门的流阻系数ζ"))
        self.assertFalse(_is_noise_symbol_entity("NMR"))
        self.assertFalse(_is_noise_symbol_entity("截止阀"))

    def test_reranker_build_candidate_text_windows_matching_tail_snippet(self):
        filler = "阀门用于控制管路流体压力与流量，在电站辅助系统中需要合理布置。" * 35  # > 1000 chars
        tail = "水电站气系统管道对阀门的密封性和强度具有较高的要求，而截止阀具有较强的密封性和方向性，因此它可以应用于水电站中压或者低压气系统中。"
        candidate = {
            "path_text": "[阀门设计与选用基础 | 正文] (1)水电站用阀门。",
            "evidence_text": filler + tail,
        }
        snippet = Reranker._build_candidate_text(
            candidate,
            query="水电站中压或低压气系统管道为什么适合选用截止阀？",
        )
        self.assertIn("截止阀具有较强的密封性和方向性", snippet)

    def test_verify_citations_allows_uncited_abstention_alongside_cited_claims_but_rejects_all_uncited(self):
        cited_ids = {"0c047b03e0d2"}
        mixed = (
            "关于水电站中压气系统管道选用截止阀的原因，当前原文未说明具体机理。\n\n"
            "关于其他行业主要选用的阀门类型，原文明确列出：\n"
            "冶金炼钢行业主要选用金属密封球阀和蝶阀[0c047b03e0d2]。"
        )
        ok, claims = QueryPipeline._verify_citations(mixed, cited_ids)
        self.assertTrue(ok, f"Expected mixed answer to pass, got claims={claims}")

        only_abstention = "关于水电站中压气系统管道选用截止阀的原因，当前原文未说明具体机理。"
        ok_none, _ = QueryPipeline._verify_citations(only_abstention, cited_ids)
        self.assertFalse(ok_none)


if __name__ == "__main__":
    unittest.main()
