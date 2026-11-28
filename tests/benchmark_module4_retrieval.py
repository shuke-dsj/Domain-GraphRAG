"""模块 4 L3 金标准对比评测脚本（基于本机真实 Neo4j 5.26 + 真实本地 Embedding 模型）。

同台对比：
  1. 旧架构基线：实体向量 + 2-hop 图遍历（_search_legacy_entity_graph）
  2. 模块 4 新架构：HippoRAG 2（Contextual Chunk 向量 + 中英 BM25 + Fact + 识别记忆 + 本地稀疏 PPR）
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extraction.chunker import SmartChunker
from src.retrieval.hybrid_search import HybridSearchEngine
from src.storage.graph_builder import GraphBuilder, make_entity_id, make_fact_id
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager

LOCAL_MODEL = str(ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2")

# 12 个模拟石油工程与测井领域父文档块（涵盖单跳、表格阈值、缩写同义、2-3跳因果、一词多义）
DOCUMENTS = [
    {
        "cid": "c_sandstone",
        "section": "3.1 碎屑岩储层岩性",
        "text": "细砂岩与中砂岩属于典型碎屑岩储层骨架岩石，颗粒分选较好，原生粒间孔隙发育。",
        "entities": [("细砂岩", "岩石", "碎屑岩储层骨架岩石"), ("碎屑岩储层", "储层类型", "含油气碎屑岩层")],
        "facts": [("细砂岩属于典型碎屑岩储层骨架岩石，原生粒间孔隙发育。", ["细砂岩", "碎屑岩储层"])],
        "rels": [("细砂岩", "碎屑岩储层", "属于")],
    },
    {
        "cid": "c_porosity_rule",
        "section": "3.2 Ⅰ类有效储层判定标准",
        "text": "温度大于120℃且地层水矿化度正常时，细砂岩有效孔隙度>=12%且渗透率>=1.0mD可判定为Ⅰ类有效储层。",
        "entities": [("有效孔隙度", "参数", "储集流体有效孔隙体积比"), ("Ⅰ类有效储层", "储层等级", "高产优质储层")],
        "facts": [("温度>120℃时细砂岩有效孔隙度>=12%且渗透率>=1.0mD判定为Ⅰ类有效储层。", ["细砂岩", "有效孔隙度", "Ⅰ类有效储层"])],
        "rels": [("有效孔隙度", "Ⅰ类有效储层", "判定")],
    },
    {
        "cid": "c_nmr",
        "section": "4.1 核磁共振测井原理",
        "text": "核磁共振测井通过观测氢核弛豫T2谱分布，直接反演岩石有效孔隙度与可动流体饱和度，不受骨架岩性影响。",
        "entities": [("核磁共振测井", "测井方法", "利用氢核弛豫T2谱测量孔隙结构"), ("T2谱", "测井曲线", "横向弛豫时间分布谱")],
        "facts": [("核磁共振测井观测T2谱分布直接反演有效孔隙度与可动流体饱和度。", ["核磁共振测井", "T2谱", "有效孔隙度"])],
        "rels": [("核磁共振测井", "有效孔隙度", "测量")],
    },
    {
        "cid": "c_nmr_abbr",
        "section": "4.2 NMR 现场解释参数",
        "text": "现场作业中 NMR 测井通常设定 T2 截止值为 33ms，用于区分束缚流体与自由流体，评估储层渗流能力。",
        "entities": [("NMR", "测井方法", "核磁共振测井英文简称"), ("T2截止值", "参数", "区分束缚与可动流体的阈值")],
        "facts": [("NMR测井设定T2截止值33ms以区分束缚流体与自由流体。", ["NMR", "T2截止值"])],
        "rels": [("NMR", "T2截止值", "使用")],
    },
    {
        "cid": "c_gr",
        "section": "4.3 自然伽马测井",
        "text": "自然伽马测井（GR）主要反映地层泥质含量，泥岩地层由于富含钾铀钍放射性元素而表现为高GR异常。",
        "entities": [("自然伽马测井", "测井方法", "测量地层天然放射性"), ("泥岩", "岩石", "高泥质含量非储层")],
        "facts": [("自然伽马测井反映地层泥质含量，泥岩表现为高GR异常。", ["自然伽马测井", "泥岩"])],
        "rels": [("自然伽马测井", "泥岩", "识别")],
    },
    {
        "cid": "c_gr_abbr",
        "section": "4.4 GR 泥质校正公式",
        "text": "当 GR 值超过 95 API 时通常指示纯泥岩基线，测井解释需采用 Larionov 非线性公式校正泥质含量。",
        "entities": [("GR", "测井曲线", "自然伽马曲线简称"), ("Larionov公式", "解释方法", "非线性泥质含量校正公式")],
        "facts": [("GR超过95 API指示泥岩基线，需用Larionov公式校正泥质含量。", ["GR", "泥岩", "Larionov公式"])],
        "rels": [("GR", "Larionov公式", "采用")],
    },
    {
        "cid": "c_table",
        "section": "5.1 储层分级定量表",
        "text": "| 储层级别 | 孔隙度范围 | 渗透率(mD) | 含油饱和度 |\n| --- | --- | --- | --- |\n| Ⅰ类 | >=12% | >=1.0 | >=60% |\n| Ⅱ类 | 8%~12% | 0.2~1.0 | 45%~60% |",
        "entities": [("Ⅱ类储层", "储层等级", "中等物性储层"), ("含油饱和度", "油气参数", "岩石孔隙中原油所占体积比")],
        "facts": [("Ⅱ类储层孔隙度范围为8%~12%，渗透率0.2~1.0mD，含油饱和度45%~60%。", ["Ⅱ类储层", "含油饱和度"])],
        "rels": [],
    },
    {
        "cid": "c_esp",
        "section": "6.1 人工举升设备",
        "text": "潜油电泵（ESP）适用于高产液深井采油作业，井下机组由多级离心泵、保护器和潜油电机组成。",
        "entities": [("潜油电泵", "设备", "井下电动离心采油机组"), ("多级离心泵", "部件", "潜油电泵增压部件")],
        "facts": [("潜油电泵由多级离心泵、保护器和潜油电机组成，用于深井高产采油。", ["潜油电泵", "多级离心泵"])],
        "rels": [("潜油电泵", "多级离心泵", "包含")],
    },
    {
        "cid": "c_bop",
        "section": "6.2 井控安全设备",
        "text": "35MPa 高压环形防喷器按照 API-16A 标准执行试压，密封胶芯耐温上限为 150℃。",
        "entities": [("高压环形防喷器", "设备", "井口防喷控制装置")],
        "facts": [("35MPa高压环形防喷器按API-16A标准试压，胶芯耐温150℃。", ["高压环形防喷器"])],
        "rels": [],
    },
    {
        "cid": "c_poly_water",
        "section": "7.1 强水淹层特征",
        "text": "注水开发后期强水淹层表现为高含水饱和度（>75%）与电阻率大幅下降，产出液几乎全部为地层水。",
        "entities": [("含水饱和度", "水淹参数", "孔隙中地层水所占体积分数"), ("强水淹层", "开发状态", "高含水产出层")],
        "facts": [("强水淹层表现为高含水饱和度(>75%)和电阻率下降，产出液多为地层水。", ["含水饱和度", "强水淹层"])],
        "rels": [("含水饱和度", "强水淹层", "指示")],
    },
    {
        "cid": "c_acid",
        "section": "8.1 酸化增产措施",
        "text": "针对近井地带泥质堵塞的低渗砂岩，采用土酸酸化可溶解黏土矿物并恢复近井渗透率。",
        "entities": [("土酸酸化", "增产工艺", "盐酸与氢氟酸混合液解堵")],
        "facts": [("土酸酸化可溶解近井堵塞的黏土矿物并恢复低渗砂岩渗透率。", ["土酸酸化", "细砂岩"])],
        "rels": [("土酸酸化", "细砂岩", "改造")],
    },
    {
        "cid": "c_logging_cable",
        "section": "8.2 电缆传输工艺",
        "text": "七芯铠装测井电缆耐温等级分为 175℃ 与 260℃，用于井下仪器供电与高速遥测信号上传。",
        "entities": [("七芯铠装测井电缆", "工具", "井下测井供电及信号传输缆")],
        "facts": [("七芯铠装测井电缆耐温175℃与260℃，负责井下供电与信号传输。", ["七芯铠装测井电缆"])],
        "rels": [],
    },
]

# 20 道金标准评测题（覆盖 5 类典型部门级真实查询）
GOLDEN_QUERIES = [
    # 1. 单跳事实 (5)
    ("细砂岩原生孔隙发育情况及所属储层类型？", {"c_sandstone"}),
    ("潜油电泵由哪些井下部件组成？", {"c_esp"}),
    ("35MPa 高压环形防喷器的耐温上限和执行标准是什么？", {"c_bop"}),
    ("土酸酸化主要用来解决什么堵塞问题？", {"c_acid"}),
    ("七芯铠装测井电缆的耐温等级有哪些？", {"c_logging_cable"}),
    # 2. 定量阈值与表格检索 (4)
    ("Ⅱ类储层的孔隙度范围和渗透率标准是多少？", {"c_table"}),
    ("Ⅰ类有效储层的温度和渗透率判定条件是什么？", {"c_porosity_rule"}),
    ("T2截止值一般设为多少毫秒来区分自由流体？", {"c_nmr_abbr"}),
    ("纯泥岩基线对应的 GR 阈值是多少 API？", {"c_gr_abbr"}),
    # 3. 缩写与同义词跨块打通 (4)
    ("NMR 测井通过什么谱来反演有效孔隙度？", {"c_nmr", "c_nmr_abbr"}),
    ("核磁共振测井区分束缚流体使用的截止值是多少？", {"c_nmr_abbr", "c_nmr"}),
    ("自然伽马曲线超过 95 API 时采用什么校正公式？", {"c_gr_abbr", "c_gr"}),
    ("GR 异常升高说明地层含有什么矿物成分？", {"c_gr", "c_gr_abbr"}),
    # 4. 2-3跳多跳推理 (4)
    ("能直接测量Ⅰ类有效储层关键孔隙度参数的测井方法是什么？", {"c_nmr", "c_porosity_rule"}),
    ("哪种测井曲线的异常可以辅助判断是否需要 Larionov 公式校正泥质？", {"c_gr", "c_gr_abbr"}),
    ("T2截止值所依托的测井方法还能测量哪种储层参数？", {"c_nmr", "c_nmr_abbr"}),
    ("如果细砂岩有效孔隙度达到 13% 且渗透率 1.5mD 属于哪类储层？", {"c_porosity_rule", "c_table"}),
    # 5. 一词多义与细节区分 (3)
    ("注水开发后期产出液全为地层水时的饱和度指标是多少？", {"c_poly_water"}),
    ("Ⅰ类或Ⅱ类储层评价中含油饱和度的下限要求是多少？", {"c_table"}),
    ("井下离心采油机组里除了保护器和电机还有什么？", {"c_esp"}),
]


def _evaluate(search_fn, queries) -> dict:
    rec5 = 0
    rec10 = 0
    mrr10 = 0.0
    latencies: list[float] = []

    for q, gold_cids in queries:
        t0 = time.perf_counter()
        results = search_fn(q)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        retrieved_cids: list[str] = []
        for item in results:
            for edge in item.get("evidence_ids", []):
                for cid in edge:
                    if cid not in retrieved_cids:
                        retrieved_cids.append(cid)

        top5 = retrieved_cids[:5]
        top10 = retrieved_cids[:10]
        if any(cid in gold_cids for cid in top5):
            rec5 += 1
        if any(cid in gold_cids for cid in top10):
            rec10 += 1
        rr = 0.0
        for rank, cid in enumerate(top10, 1):
            if cid in gold_cids:
                rr = 1.0 / rank
                break
        mrr10 += rr

    n = len(queries)
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(n - 1, int(0.95 * n))]
    return {
        "recall_at_5": round(rec5 / n, 4),
        "recall_at_10": round(rec10 / n, 4),
        "mrr_at_10": round(mrr10 / n, 4),
        "p95_ms": round(p95, 2),
        "avg_ms": round(sum(latencies) / n, 2),
    }


def main() -> int:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    graph = f"bench_m4_{uuid.uuid4().hex[:8]}"

    client = Neo4jClient(uri, user, password, graph_name=graph)
    try:
        client.init_schema()
        builder = GraphBuilder(client)
        chunks, entities, relations, facts = [], [], [], []
        for idx, d in enumerate(DOCUMENTS, 1):
            chunks.append(
                {
                    "chunk_id": d["cid"],
                    "text": d["text"],
                    "contextual_text": f"[文档: 测井工程手册.md | 章节: {d['section']}]\n{d['text']}",
                    "source_doc": "测井工程手册.md",
                    "document_id": "bench_doc",
                    "position": idx,
                    "level": "parent",
                    "section_path": d["section"],
                }
            )
            for name, etype, desc in d["entities"]:
                entities.append(
                    {
                        "entity_id": make_entity_id(etype, name),
                        "name": name,
                        "type": etype,
                        "description": desc,
                        "aliases": [],
                        "chunk_id": d["cid"],
                    }
                )
            for src, tgt, rtype in d["rels"]:
                relations.append({"source": src, "target": tgt, "relation_type": rtype, "evidence": d["text"], "chunk_id": d["cid"]})
            for stmt, ents in d["facts"]:
                facts.append(
                    {
                        "fact_id": make_fact_id(d["cid"], stmt),
                        "statement": stmt,
                        "entities": ents,
                        "evidence": d["text"],
                        "chunk_id": d["cid"],
                    }
                )

        builder.write_document(chunks, entities, relations, facts=facts)

        # 建立非破坏性同义边 [:SYNONYM_OF]（模拟模块 5 输出）
        synonym_pairs = [
            (make_entity_id("测井方法", "NMR"), make_entity_id("测井方法", "核磁共振测井"), 0.95),
            (make_entity_id("测井曲线", "GR"), make_entity_id("测井方法", "自然伽马测井"), 0.94),
        ]
        for id_a, id_b, w in synonym_pairs:
            client.execute_write(
                "MATCH (a:Entity {entity_id: $a, graph: $graph}), (b:Entity {entity_id: $b, graph: $graph}) "
                "MERGE (a)-[r:SYNONYM_OF]->(b) SET r.weight = $w",
                {"a": id_a, "b": id_b, "graph": graph, "w": w},
            )

        vector = VectorIndexManager(client, model_name=LOCAL_MODEL, device="cpu", offline_mode=True)
        vector.embed_and_update_entities()
        vector.embed_and_update_chunks()
        vector.embed_and_update_facts()
        vector.create_index()
        vector.create_chunk_and_fact_indexes()

        engine = HybridSearchEngine(client, vector, default_hop_depth=2, top_k_entities=5)

        legacy_metrics = _evaluate(lambda q: engine._search_legacy_entity_graph(q), GOLDEN_QUERIES)
        hippo_metrics = _evaluate(lambda q: engine.search_hipporag2(q, top_k=10), GOLDEN_QUERIES)

        print("LEGACY_BASELINE=", legacy_metrics)
        print("MODULE4_HIPPORAG2=", hippo_metrics)

        if hippo_metrics["recall_at_10"] < 0.85 or hippo_metrics["mrr_at_10"] < 0.70:
            raise AssertionError(f"未达模块 4 金标准门槛: {hippo_metrics}")
        if hippo_metrics["recall_at_10"] <= legacy_metrics["recall_at_10"]:
            raise AssertionError("模块 4 未显著优于旧架构基线")
        print("BENCHMARK_MODULE4=PASS")
        return 0
    finally:
        try:
            client.clear_graph()
        finally:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
