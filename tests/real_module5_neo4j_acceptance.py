"""模块 5 L2/L3 真实 Neo4j 5.26 + 真实本地模型端到端验收脚本。

验证闭环：
  1. 跨文档入库 Doc A（核磁共振测井 + 砂岩）与 Doc B（NMR + 砂岩），自动建立 [:SYNONYM_OF] 非破坏性同义边；
  2. 调用模块 4 HippoRAG 2 PPR 检索引擎查询 "NMR"，实测跨文档同时召回 Doc A 与 Doc B；
  3. 调用 DocumentLifecycleManager.delete_document("doc_A") 原子清理 Doc A，验证：
     - Doc A 的 Chunk/Fact 与独有实体 核磁共振测井 彻底清除（0 幽灵知识）；
     - Doc B 的 Chunk/Fact 与共享实体 砂岩 100% 完好；
     - audit_graph_integrity() 全 0 告警、0 悬空/孤立节点；
  4. 验证 SynonymEdgeEngine.rollback_run() 按 run_id 精确撤回同义边。
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.resolution.synonym_engine import SynonymEdgeEngine
from src.retrieval.hybrid_search import HybridSearchEngine
from src.storage.graph_builder import GraphBuilder, make_entity_id, make_fact_id
from src.storage.lifecycle import DocumentLifecycleManager
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager

LOCAL_MODEL = str(ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2")


def main() -> int:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")
    graph = f"m5_real_{uuid.uuid4().hex[:8]}"

    client = Neo4jClient(uri, user, password, graph_name=graph)
    try:
        client.init_schema()
        builder = GraphBuilder(client)

        # 1. 入库 Doc A
        doc_a_chunks = [
            {
                "chunk_id": "chunk_a1",
                "document_id": "doc_A",
                "text": "核磁共振测井通过观测T2谱直接计算砂岩有效孔隙度。",
                "contextual_text": "[文档: doc_A.md | 章节: 测井方法]\n核磁共振测井通过观测T2谱直接计算砂岩有效孔隙度。",
                "source_doc": "doc_A.md",
                "position": 1,
                "level": "parent",
            }
        ]
        doc_a_entities = [
            {
                "entity_id": make_entity_id("测井方法", "核磁共振测井"),
                "name": "核磁共振测井",
                "type": "测井方法",
                "description": "氢核弛豫测井技术",
                "aliases": [],
                "chunk_id": "chunk_a1",
            },
            {
                "entity_id": make_entity_id("岩石", "砂岩"),
                "name": "砂岩",
                "type": "岩石",
                "description": "碎屑岩有效储层",
                "aliases": [],
                "chunk_id": "chunk_a1",
            },
        ]
        doc_a_rels = [
            {
                "source": "核磁共振测井",
                "target": "砂岩",
                "relation_type": "测量",
                "evidence": "核磁共振测井测量砂岩",
                "chunk_id": "chunk_a1",
            }
        ]
        doc_a_facts = [
            {
                "fact_id": make_fact_id("chunk_a1", "核磁共振测井通过T2谱计算砂岩有效孔隙度"),
                "statement": "核磁共振测井通过T2谱计算砂岩有效孔隙度",
                "entities": ["核磁共振测井", "砂岩"],
                "chunk_id": "chunk_a1",
                "document_id": "doc_A",
            }
        ]
        builder.write_document(doc_a_chunks, doc_a_entities, doc_a_rels, facts=doc_a_facts)

        # 2. 增量入库 Doc B（使用缩写 NMR，共享 砂岩）
        doc_b_chunks = [
            {
                "chunk_id": "chunk_b1",
                "document_id": "doc_B",
                "text": "现场作业中 NMR 设定 T2 截止值为 33ms 用于砂岩流体识别。",
                "contextual_text": "[文档: doc_B.md | 章节: 现场参数]\n现场作业中 NMR 设定 T2 截止值为 33ms 用于砂岩流体识别。",
                "source_doc": "doc_B.md",
                "position": 1,
                "level": "parent",
            }
        ]
        doc_b_entities = [
            {
                "entity_id": make_entity_id("测井方法", "NMR"),
                "name": "NMR",
                "type": "测井方法",
                "description": "核磁共振测井英文缩写",
                "aliases": [],
                "chunk_id": "chunk_b1",
            },
            {
                "entity_id": make_entity_id("岩石", "砂岩"),
                "name": "砂岩",
                "type": "岩石",
                "description": "碎屑岩有效储层",
                "aliases": [],
                "chunk_id": "chunk_b1",
            },
        ]
        doc_b_rels = [
            {
                "source": "NMR",
                "target": "砂岩",
                "relation_type": "识别",
                "evidence": "NMR用于砂岩流体识别",
                "chunk_id": "chunk_b1",
            }
        ]
        doc_b_facts = [
            {
                "fact_id": make_fact_id("chunk_b1", "NMR设定T2截止值33ms用于砂岩流体识别"),
                "statement": "NMR设定T2截止值33ms用于砂岩流体识别",
                "entities": ["NMR", "砂岩"],
                "chunk_id": "chunk_b1",
                "document_id": "doc_B",
            }
        ]
        builder.write_document(doc_b_chunks, doc_b_entities, doc_b_rels, facts=doc_b_facts)

        vector = VectorIndexManager(client, model_name=LOCAL_MODEL, device="cpu", offline_mode=True)
        vector.embed_and_update_entities()
        vector.embed_and_update_chunks()
        vector.embed_and_update_facts()

        # 3. 非破坏性同义边链接（NMR <-> 核磁共振测井）
        syn_engine = SynonymEdgeEngine(
            abbreviations={"NMR": "核磁共振测井"},
            embedding_model=vector.model,
        )
        links = syn_engine.build_links(doc_b_entities, doc_a_entities)
        written = syn_engine.apply_to_neo4j(client, links, run_id="run_b_v1")
        if written["synonym_edges_written"] < 1:
            raise AssertionError(f"未能建立跨文档同义边: {links}")
        print(f"SYNONYM_EDGE_WRITTEN=PASS count={written['synonym_edges_written']}")

        # 4. HippoRAG 2 检索 "NMR" 必须同时跨同义边召回 doc_A 和 doc_B
        search_engine = HybridSearchEngine(client, vector)
        hits = search_engine.search_hipporag2("NMR 测井 T2谱 孔隙度", top_k=5)
        hit_cids = [h["parent_chunk_id"] for h in hits]
        if "chunk_a1" not in hit_cids or "chunk_b1" not in hit_cids:
            raise AssertionError(f"跨文档同义边未能双双召回: {hit_cids}")
        print(f"CROSS_DOC_SYNONYM_RETRIEVAL=PASS hits={hit_cids}")

        # 5. 文档原子删除 & 孤立实体 GC（删除 doc_A，保留 doc_B 和共享实体 砂岩）
        lifecycle = DocumentLifecycleManager(client)
        gc_report = lifecycle.delete_document("doc_A")
        print("GC_REPORT=", gc_report)

        integrity = lifecycle.audit_graph_integrity()
        print("INTEGRITY_AUDIT=", integrity)
        if any(v != 0 for v in integrity.values()):
            raise AssertionError(f"图谱完整性巡检发现异常: {integrity}")

        remaining_entities = {
            r["name"]
            for r in client.run("MATCH (e:Entity {graph: $graph}) RETURN e.name AS name", {"graph": graph})
        }
        if "核磁共振测井" in remaining_entities:
            raise AssertionError("Doc A 独有实体 核磁共振测井 未被 GC 清理")
        if "砂岩" not in remaining_entities or "NMR" not in remaining_entities:
            raise AssertionError(f"Doc B 或共享实体被误删: {remaining_entities}")
        print("LIFECYCLE_GC_ISOLATION=PASS")

        # 6. 验证按 run_id 回滚同义边（补充一个临时测试边再撤回）
        tmp_links = {
            "synonym_edges": [
                {
                    "source_entity_id": make_entity_id("测井方法", "NMR"),
                    "target_entity_id": make_entity_id("岩石", "砂岩"),
                    "weight": 0.9,
                    "confidence": 0.9,
                    "method": "test",
                }
            ],
            "is_a_edges": [],
        }
        syn_engine.apply_to_neo4j(client, tmp_links, run_id="run_rollback_test")
        deleted_edges = SynonymEdgeEngine.rollback_run(client, "run_rollback_test")
        if deleted_edges != 1:
            raise AssertionError(f"回滚指定 run_id 边数异常: {deleted_edges}")
        print("SYNONYM_ROLLBACK=PASS")
        print("MODULE5_REAL_NEO4J=PASS")
        return 0
    finally:
        try:
            client.clear_graph()
        finally:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
