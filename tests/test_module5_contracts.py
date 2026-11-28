import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from src.resolution.coarse_clustering import CoarseClusterer
from src.resolution.llm_disambiguator import LLMDisambiguator
from src.resolution.synonym_engine import SynonymEdgeEngine
from src.storage.graph_builder import make_entity_id
from src.storage.lifecycle import DocumentLifecycleManager


class Module5ClusteringAndAbstainTests(unittest.TestCase):
    @patch("src.resolution.coarse_clustering.load_embedding_model")
    def test_type_bucket_isolation_and_order_invariance(self, load_model):
        # 让相同向量落在不同 type 上：跨类型绝对不能聚到同一簇，且打乱顺序结果一致
        vec_map = {
            "孔隙度 岩石孔隙占比": [1.0, 0.0],
            "孔隙度测井 测量孔隙方法": [0.99, 0.14],  # 向量高度相似但 type 不同
            "有效孔隙度 有效占比": [0.96, 0.28],     # 同 type 且高相似
        }

        class FakeModel:
            def encode(self, texts, normalize_embeddings=True):
                return np.array([vec_map[t] for t in texts], dtype=np.float32)

        load_model.return_value = FakeModel()
        clusterer = CoarseClusterer(model_name="local", threshold=0.8)

        e1 = {"entity_id": "1", "name": "孔隙度", "type": "参数", "description": "岩石孔隙占比"}
        e2 = {"entity_id": "2", "name": "孔隙度测井", "type": "方法", "description": "测量孔隙方法"}
        e3 = {"entity_id": "3", "name": "有效孔隙度", "type": "参数", "description": "有效占比"}

        c_forward = clusterer.cluster([e1, e2, e3])
        c_reverse = clusterer.cluster([e3, e2, e1])
        norm = lambda cls: sorted(sorted(x["name"] for x in g) for g in cls)
        self.assertEqual(norm(c_forward), norm(c_reverse))
        # 孔隙度测井(方法) 绝不能和 参数 合并
        self.assertIn(["孔隙度测井"], norm(c_forward))
        self.assertIn(["孔隙度", "有效孔隙度"], norm(c_forward))

    def test_llm_disambiguator_abstains_on_low_confidence_or_failure(self):
        low_conf_llm = SimpleNamespace(
            chat=lambda msgs, **kw: json.dumps(
                {"decision": "same_entity", "canonical": "砂岩", "confidence": 0.62, "reason": "不确定"}
            )
        )
        judge = LLMDisambiguator(low_conf_llm, min_confidence=0.85)
        res = judge.decide_pair({"name": "细砂岩", "type": "岩石"}, {"name": "砂岩", "type": "岩石"})
        self.assertEqual(res["decision"], "abstain")

        broken_llm = SimpleNamespace(chat=MagicMock(side_effect=RuntimeError("timeout")))
        res_err = LLMDisambiguator(broken_llm).decide_pair(
            {"name": "A", "type": "岩石"}, {"name": "B", "type": "岩石"}
        )
        self.assertEqual(res_err["decision"], "abstain")


class Module5ThirtyPairGoldenBenchmarkTests(unittest.TestCase):
    def test_30_pair_synonym_precision_recall_and_polysemy_alerts(self):
        # 构造 30 对标注集（15 对真同义 + 15 对强干扰负样本：跨类型、上下位、同类异物、链式陷阱）
        abbreviations = {
            "NMR": "核磁共振测井",
            "GR": "自然伽马",
            "ESP": "潜油电泵",
            "BOP": "防喷器",
            "SP": "自然电位",
            "AC": "声波时差",
            "RT": "深侧向电阻率",
            "CNL": "补偿中子",
            "DEN": "岩性密度",
        }
        # 模拟定义向量：同义对余弦 > 0.90，上下位/兄弟概念 < 0.78，一词多义 < 0.35
        pair_definitions = [
            # 9 对缩写同义 (dict 路)
            (("NMR", "测井方法", "核磁共振测量T2谱"), ("核磁共振测井", "测井方法", "氢核弛豫测井"), True),
            (("GR", "测井曲线", "地层天然放射性曲线"), ("自然伽马", "测井曲线", "测量泥质放射性"), True),
            (("ESP", "设备", "井下电动离心泵"), ("潜油电泵", "设备", "深井电泵举升机组"), True),
            (("BOP", "设备", "井口防喷安全器"), ("防喷器", "设备", "井控防喷装置"), True),
            (("SP", "测井曲线", "自然电位曲线"), ("自然电位", "测井曲线", "渗透层电位异常"), True),
            (("AC", "测井曲线", "纵波声波时差"), ("声波时差", "测井曲线", "声波慢度测量"), True),
            (("RT", "测井曲线", "原状地层真电阻率"), ("深侧向电阻率", "测井曲线", "深探测电阻率"), True),
            (("CNL", "测井曲线", "中子孔隙度曲线"), ("补偿中子", "测井曲线", "双源距中子测井"), True),
            (("DEN", "测井曲线", "地层体积密度"), ("岩性密度", "测井曲线", "伽马-伽马密度"), True),
            # 6 对语义/规范写法同义 (vector / LLM 路)
            (("含油饱和度", "油气参数", "油相孔隙占比"), ("原油饱和度", "油气参数", "油相孔隙占比"), True),
            (("有效储层", "储层等级", "能产油气储层"), ("工业油气储层", "储层等级", "能产油气储层"), True),
            (("渗透率", "物性参数", "流体通过岩石能力"), ("绝对渗透率", "物性参数", "流体通过岩石能力"), True),
            (("土酸酸化", "工艺", "盐酸氢氟酸解堵"), ("混酸解堵工艺", "工艺", "盐酸氢氟酸解堵"), True),
            (("七芯测井电缆", "工具", "井下七芯铠装缆"), ("七芯铠装测井电缆", "工具", "井下七芯铠装缆"), True),
            (("泥岩基线", "解释标志", "纯泥岩伽马基线"), ("泥岩参考基线", "解释标志", "纯泥岩伽马基线"), True),
            # 15 对负样本（绝对不能误连为 SYNONYM_OF）
            # - 4 对跨类型陷阱
            (("孔隙度", "参数", "岩石孔隙比例"), ("孔隙度测井", "方法", "岩石孔隙比例"), False),
            (("饱和度", "参数", "流体占比"), ("饱和度计算", "方法", "流体占比"), False),
            (("密度", "参数", "体积密度"), ("密度测井", "方法", "体积密度"), False),
            (("自然伽马", "测井曲线", "放射性值"), ("自然伽马仪", "测井仪器", "放射性值"), False),
            # - 5 对上下位修饰陷阱（砂岩 vs 细砂岩 等，由 LLM 判为 is_a，绝不建同义边）
            (("砂岩", "岩石", "碎屑骨架岩"), ("细砂岩", "岩石", "细粒碎屑岩"), False),
            (("砂岩", "岩石", "碎屑骨架岩"), ("中砂岩", "岩石", "中粒碎屑岩"), False),
            (("储层", "地质体", "储集油气地层"), ("有效储层", "地质体", "可开采储集地层"), False),
            (("防喷器", "设备", "井口密封装置"), ("环形防喷器", "设备", "环形胶芯防喷装置"), False),
            (("离心机轴承", "部件", "离心机支撑件"), ("高速离心机轴承", "部件", "高速工况支撑件"), False),
            # - 6 对同类异物 / 链式陷阱
            (("砂岩", "岩石", "高孔渗储层岩"), ("泥岩", "岩石", "致密非储层盖层"), False),
            (("页岩", "岩石", "富有机质烃源岩"), ("白云岩", "岩石", "碳酸盐岩储层"), False),
            (("含油饱和度", "参数", "原油体积分数"), ("含水饱和度", "参数", "地层水体积分数"), False),
            (("抽油机", "设备", "有杆泵抽油机"), ("螺杆泵", "设备", "转子定子螺杆泵"), False),
            (("射孔枪", "工具", "聚能射孔器材"), ("封隔器", "工具", "井下环空密封器"), False),
            (("孔隙度", "参数", "储集空间大小"), ("渗透率", "参数", "流体渗流能力"), False),
        ]

        # 构造可控嵌入向量确保语义同义对余弦 >= 0.93，不同概念余弦 <= 0.45，一词多义 < 0.30
        base_vecs: dict[str, np.ndarray] = {}
        semantic_buckets = [
            (["含油饱和度", "原油饱和度"], np.array([1.0, 0.0, 0.0, 0.0])),
            (["有效储层", "工业油气储层"], np.array([0.0, 1.0, 0.0, 0.0])),
            (["渗透率", "绝对渗透率"], np.array([0.0, 0.0, 1.0, 0.0])),
            (["土酸酸化", "混酸解堵工艺"], np.array([0.7, 0.7, 0.0, 0.0])),
            (["七芯测井电缆", "七芯铠装测井电缆"], np.array([0.0, 0.7, 0.7, 0.0])),
            (["泥岩基线", "泥岩参考基线"], np.array([0.7, 0.0, 0.7, 0.0])),
            # 上下位与干扰项放到不同正交方向
            (["砂岩"], np.array([0.5, 0.5, 0.5, 0.0])),
            (["细砂岩"], np.array([0.4, 0.5, 0.5, 0.45])),
            (["中砂岩"], np.array([0.5, 0.4, 0.5, 0.45])),
            (["含水饱和度"], np.array([0.0, 0.0, 0.0, 1.0])),
        ]
        for names, vec in semantic_buckets:
            unit = vec / np.linalg.norm(vec)
            for n in names:
                base_vecs[n] = unit

        class BenchmarkEmbedder:
            def encode(self, texts, normalize_embeddings=True):
                out = []
                for idx, t in enumerate(texts):
                    matched = None
                    for k, v in base_vecs.items():
                        if t.startswith(k + " ") or t == k:
                            matched = v
                            break
                    if matched is None:
                        # 其他实体按索引给低相关伪正交方向
                        v = np.zeros(32, dtype=np.float32)
                        v[idx % 28 + 4] = 1.0
                        out.append(v)
                    else:
                        padded = np.zeros(32, dtype=np.float32)
                        padded[:4] = matched
                        out.append(padded)
                return np.asarray(out, dtype=np.float32)

        def fake_judge_chat(msgs, **kw):
            content = msgs[0]["content"]
            # 上下位修饰对判为 is_a，其余非同义对判为 distinct
            if ("细砂岩" in content or "中砂岩" in content or "环形防喷器" in content or "高速离心机轴承" in content or ("有效储层" in content and "储层" in content)):
                return json.dumps({"decision": "is_a", "canonical": "砂岩", "confidence": 0.92, "reason": "上下位"})
            if "七芯" in content:
                return json.dumps({"decision": "same_entity", "canonical": "七芯铠装测井电缆", "confidence": 0.94, "reason": "同义"})
            return json.dumps({"decision": "distinct", "canonical": None, "confidence": 0.95, "reason": "不同概念"})

        judge = LLMDisambiguator(SimpleNamespace(chat=fake_judge_chat))
        engine = SynonymEdgeEngine(
            abbreviations=abbreviations,
            embedding_model=BenchmarkEmbedder(),
            llm_disambiguator=judge,
        )

        tp = fp = fn = cross_type_err = 0
        for ea_t, eb_t, is_gold_syn in pair_definitions:
            ea = {"name": ea_t[0], "type": ea_t[1], "description": ea_t[2]}
            eb = {"name": eb_t[0], "type": eb_t[1], "description": eb_t[2]}
            links = engine.build_links([ea], [eb])
            predicted_syn = len(links["synonym_edges"]) > 0
            if predicted_syn and ea_t[1] != eb_t[1]:
                cross_type_err += 1
            if predicted_syn and is_gold_syn:
                tp += 1
            elif predicted_syn and not is_gold_syn:
                fp += 1
            elif not predicted_syn and is_gold_syn:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        self.assertEqual(cross_type_err, 0)
        self.assertGreaterEqual(precision, 0.95)
        self.assertGreaterEqual(recall, 0.92)

        # 验证一词多义检测（同名不同义“饱和度”）
        poly_entities = [
            {"name": "饱和度", "type": "参数", "context_definition": "含油饱和度指原油体积分数"},
            {"name": "饱和度", "type": "参数", "context_definition": "含水饱和度指地层水占比"},
        ]

        class PolyEmbedder:
            def encode(self, texts, normalize_embeddings=True):
                return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        poly_engine = SynonymEdgeEngine(embedding_model=PolyEmbedder())
        alerts = poly_engine.detect_polysemy_conflicts(poly_entities)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["action"], "keep_separate_contexts")


class Module5LifecycleContractTests(unittest.TestCase):
    def test_delete_document_executes_atomic_gc_batch_and_reports_counts(self):
        calls = []

        def fake_run(cypher, params=None):
            calls.append(cypher)
            if "RETURN c.chunk_id AS cid" in cypher:
                return [{"cid": "c1"}, {"cid": "c2"}]
            if "WHERE f.document_id = $doc_id" in cypher:
                return [{"cnt": 3}]
            if "WHERE type(r) = 'RELATES'" in cypher:
                return [{"remaining": []}, {"remaining": ["c_other"]}]
            if "MATCH (e:Entity" in cypher:
                # before=5, after=3 -> 2 orphan entities deleted
                return [{"cnt": 5}] if len([x for x in calls if "MATCH (e:Entity" in x]) == 1 else [{"cnt": 3}]
            return []

        batch_mock = MagicMock()
        client = SimpleNamespace(graph_name="g", run=fake_run, execute_write_batch=batch_mock)
        mgr = DocumentLifecycleManager(client)
        report = mgr.delete_document("doc_v1")

        self.assertEqual(report["deleted_chunks"], 2)
        self.assertEqual(report["deleted_facts"], 3)
        self.assertEqual(report["deleted_relations"], 1)
        self.assertEqual(report["updated_relations"], 1)
        self.assertEqual(report["deleted_orphan_entities"], 2)
        batch_mock.assert_called_once()
        stmts = batch_mock.call_args.args[0]
        self.assertEqual(len(stmts), 4)


if __name__ == "__main__":
    unittest.main()
