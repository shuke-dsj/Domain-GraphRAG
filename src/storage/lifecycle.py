"""文档生命周期管理器 —— 原子清理旧版文档、增量替换 V1->V2 与孤立实体/悬空边 GC"""

from __future__ import annotations

import logging
from pathlib import Path
import shutil

from src.storage.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


class DocumentLifecycleManager:
    """负责单文档原子删除、V1->V2 增量切换与零残留图谱垃圾回收（GC）。"""

    def __init__(self, client: Neo4jClient):
        self.client = client
        self.graph_name = client.graph_name

    def delete_document(self, document_id: str) -> dict[str, int]:
        """在单事务中原子清理指定文档的全部 Chunk、Fact、专属关系及无引用的孤立 Entity。"""
        if not document_id:
            return {
                "deleted_chunks": 0,
                "deleted_facts": 0,
                "deleted_relations": 0,
                "updated_relations": 0,
                "deleted_orphan_entities": 0,
            }

        graph = self.graph_name
        chunk_rows = self.client.run(
            "MATCH (c:Chunk {graph: $graph}) WHERE c.document_id = $doc_id RETURN c.chunk_id AS cid",
            {"graph": graph, "doc_id": document_id},
        )
        cids = [r["cid"] for r in chunk_rows if r.get("cid")]

        fact_rows = self.client.run(
            "MATCH (f:Fact {graph: $graph}) WHERE f.document_id = $doc_id OR f.chunk_id IN $cids "
            "RETURN count(f) AS cnt",
            {"graph": graph, "doc_id": document_id, "cids": cids},
        )
        facts_to_delete = int(fact_rows[0]["cnt"]) if fact_rows else 0

        if not cids and facts_to_delete == 0:
            return {
                "deleted_chunks": 0,
                "deleted_facts": 0,
                "deleted_relations": 0,
                "updated_relations": 0,
                "deleted_orphan_entities": 0,
            }

        rel_rows = self.client.run(
            "MATCH (:Entity {graph: $graph})-[r]->(:Entity {graph: $graph}) "
            "WHERE type(r) = 'RELATES' AND any(cid IN coalesce(r.chunk_ids, []) WHERE cid IN $cids) "
            "RETURN [cid IN coalesce(r.chunk_ids, []) WHERE NOT cid IN $cids] AS remaining",
            {"graph": graph, "cids": cids},
        )
        rel_to_delete = sum(1 for r in rel_rows if not (r.get("remaining") or []))
        rel_to_update = len(rel_rows) - rel_to_delete

        before_entities_row = self.client.run(
            "MATCH (e:Entity {graph: $graph}) RETURN count(e) AS cnt",
            {"graph": graph},
        )
        before_entities = int(before_entities_row[0]["cnt"]) if before_entities_row else 0

        statements = [
            (
                "MATCH (f:Fact {graph: $graph}) "
                "WHERE f.document_id = $doc_id OR f.chunk_id IN $cids "
                "DETACH DELETE f",
                {"graph": graph, "doc_id": document_id, "cids": cids},
            ),
            (
                "MATCH (:Entity {graph: $graph})-[r]->(:Entity {graph: $graph}) "
                "WHERE type(r) = 'RELATES' AND any(cid IN coalesce(r.chunk_ids, []) WHERE cid IN $cids) "
                "SET r.chunk_ids = [cid IN coalesce(r.chunk_ids, []) WHERE NOT cid IN $cids] "
                "WITH r WHERE size(r.chunk_ids) = 0 "
                "DELETE r",
                {"graph": graph, "cids": cids},
            ),
            (
                "MATCH (c:Chunk {graph: $graph}) "
                "WHERE c.document_id = $doc_id OR c.chunk_id IN $cids "
                "DETACH DELETE c",
                {"graph": graph, "doc_id": document_id, "cids": cids},
            ),
            (
                "MATCH (e:Entity {graph: $graph}) "
                "WHERE NOT EXISTS { MATCH (e)-[r1]->(c:Chunk {graph: $graph}) WHERE type(r1) = 'APPEARS_IN' } "
                "  AND NOT EXISTS { MATCH (f:Fact {graph: $graph})-[r2]->(e) WHERE type(r2) = 'INVOLVES' } "
                "DETACH DELETE e",
                {"graph": graph},
            ),
        ]
        self.client.execute_write_batch(statements)
        try:
            from src.retrieval.hybrid_search import bump_graph_version

            bump_graph_version(graph)
        except Exception:
            pass

        after_entities_row = self.client.run(
            "MATCH (e:Entity {graph: $graph}) RETURN count(e) AS cnt",
            {"graph": graph},
        )
        after_entities = int(after_entities_row[0]["cnt"]) if after_entities_row else 0
        deleted_orphans = max(0, before_entities - after_entities)

        report = {
            "deleted_chunks": len(cids),
            "deleted_facts": facts_to_delete,
            "deleted_relations": rel_to_delete,
            "updated_relations": rel_to_update,
            "deleted_orphan_entities": deleted_orphans,
        }
        logger.info("Document GC completed doc_id=%s report=%s", document_id, report)
        return report

    def replace_document(
        self,
        pipeline,
        old_document_id: str,
        new_text: str,
        source_doc: str,
        *,
        extracted_dir: str | Path | None = None,
        skip_resolution: bool = False,
        new_document_id: str | None = None,
    ) -> dict:
        """原子 V1->V2 增量替换：先以 is_active=False 预写 V2，单事务切换后清理 V1（V2 失败则 V1 完好保留）。"""
        import inspect

        graph = self.graph_name
        ver_rows = self.client.run(
            "MATCH (c:Chunk {graph: $graph}) WHERE c.document_id = $doc_id "
            "RETURN coalesce(max(c.doc_version), 1) AS max_ver",
            {"graph": graph, "doc_id": old_document_id},
        )
        old_ver = int(ver_rows[0]["max_ver"]) if ver_rows and ver_rows[0].get("max_ver") is not None else 1
        new_ver = old_ver + 1

        run_params = inspect.signature(pipeline.run_from_texts).parameters
        supports_staged_active = "is_active" in run_params and "doc_version" in run_params

        if supports_staged_active:
            ingest_results = pipeline.run_from_texts(
                [new_text],
                source_doc=source_doc,
                skip_resolution=skip_resolution,
                document_id=new_document_id,
                doc_version=new_ver,
                is_active=False,
            )
            v2_info = ingest_results[0] if ingest_results else {}
            v2_doc_id = v2_info.get("document_id") or new_document_id or old_document_id

            # 在单事务内原子关闭 V1 并激活 V2，期间不留半成品真空期
            flip_stmts = [
                (
                    "MATCH (c:Chunk {graph: $graph}) WHERE c.document_id = $old_id AND coalesce(c.doc_version, 1) < $new_ver "
                    "SET c.is_active = false",
                    {"graph": graph, "old_id": old_document_id, "new_ver": new_ver},
                ),
                (
                    "MATCH (f:Fact {graph: $graph}) WHERE f.document_id = $old_id AND coalesce(f.doc_version, 1) < $new_ver "
                    "SET f.is_active = false",
                    {"graph": graph, "old_id": old_document_id, "new_ver": new_ver},
                ),
                (
                    "MATCH (c:Chunk {graph: $graph}) WHERE c.document_id = $v2_id AND coalesce(c.doc_version, 1) = $new_ver "
                    "SET c.is_active = true",
                    {"graph": graph, "v2_id": v2_doc_id, "new_ver": new_ver},
                ),
                (
                    "MATCH (f:Fact {graph: $graph}) WHERE f.document_id = $v2_id AND coalesce(f.doc_version, 1) = $new_ver "
                    "SET f.is_active = true",
                    {"graph": graph, "v2_id": v2_doc_id, "new_ver": new_ver},
                ),
            ]
            self.client.execute_write_batch(flip_stmts)
            try:
                from src.retrieval.hybrid_search import bump_graph_version

                bump_graph_version(graph)
            except Exception:
                pass

            # 原子切换成功后再安全 GC 旧版本节点与检查点
            if v2_doc_id != old_document_id:
                gc_report = self.delete_document(old_document_id)
                if extracted_dir is not None:
                    old_dir = Path(extracted_dir) / "documents" / old_document_id
                    if old_dir.exists():
                        shutil.rmtree(old_dir, ignore_errors=True)
            else:
                gc_report = self._gc_inactive_versions(old_document_id, keep_version=new_ver)
            return {
                "doc_version": new_ver,
                "atomic_switch": True,
                "gc_report": gc_report,
                "v2_result": v2_info,
            }

        # 兼容未改造旧 pipeline 替身
        gc_report = self.delete_document(old_document_id)
        if extracted_dir is not None:
            old_dir = Path(extracted_dir) / "documents" / old_document_id
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
        ingest_results = pipeline.run_from_texts(
            [new_text],
            source_doc=source_doc,
            skip_resolution=skip_resolution,
            document_id=new_document_id,
        )
        return {
            "doc_version": new_ver,
            "atomic_switch": False,
            "gc_report": gc_report,
            "v2_result": ingest_results[0] if ingest_results else {},
        }

    def _gc_inactive_versions(self, document_id: str, *, keep_version: int) -> dict[str, int]:
        graph = self.graph_name
        old_cids_rows = self.client.run(
            "MATCH (c:Chunk {graph: $graph}) WHERE c.document_id = $doc_id AND coalesce(c.doc_version, 1) < $keep "
            "RETURN c.chunk_id AS cid",
            {"graph": graph, "doc_id": document_id, "keep": keep_version},
        )
        cids = [r["cid"] for r in old_cids_rows if r.get("cid")]
        fact_rows = self.client.run(
            "MATCH (f:Fact {graph: $graph}) WHERE f.document_id = $doc_id AND coalesce(f.doc_version, 1) < $keep "
            "RETURN count(f) AS cnt",
            {"graph": graph, "doc_id": document_id, "keep": keep_version},
        )
        old_facts = int(fact_rows[0]["cnt"]) if fact_rows else 0
        if not cids and old_facts == 0:
            return {"deleted_chunks": 0, "deleted_facts": 0, "deleted_relations": 0, "updated_relations": 0, "deleted_orphan_entities": 0}
        statements = [
            (
                "MATCH (f:Fact {graph: $graph}) WHERE f.document_id = $doc_id AND coalesce(f.doc_version, 1) < $keep DETACH DELETE f",
                {"graph": graph, "doc_id": document_id, "keep": keep_version},
            ),
            (
                "MATCH (:Entity {graph: $graph})-[r]->(:Entity {graph: $graph}) "
                "WHERE type(r) = 'RELATES' AND any(cid IN coalesce(r.chunk_ids, []) WHERE cid IN $cids) "
                "SET r.chunk_ids = [cid IN coalesce(r.chunk_ids, []) WHERE NOT cid IN $cids] "
                "WITH r WHERE size(r.chunk_ids) = 0 DELETE r",
                {"graph": graph, "cids": cids},
            ),
            (
                "MATCH (c:Chunk {graph: $graph}) WHERE c.document_id = $doc_id AND coalesce(c.doc_version, 1) < $keep DETACH DELETE c",
                {"graph": graph, "doc_id": document_id, "keep": keep_version},
            ),
            (
                "MATCH (e:Entity {graph: $graph}) "
                "WHERE NOT EXISTS { MATCH (e)-[r1]->(c:Chunk {graph: $graph}) WHERE type(r1) = 'APPEARS_IN' } "
                "  AND NOT EXISTS { MATCH (f:Fact {graph: $graph})-[r2]->(e) WHERE type(r2) = 'INVOLVES' } "
                "DETACH DELETE e",
                {"graph": graph},
            ),
        ]
        self.client.execute_write_batch(statements)
        try:
            from src.retrieval.hybrid_search import bump_graph_version

            bump_graph_version(graph)
        except Exception:
            pass
        return {"deleted_chunks": len(cids), "deleted_facts": old_facts, "deleted_relations": 0, "updated_relations": 0, "deleted_orphan_entities": 0}

    def audit_graph_integrity(self) -> dict[str, int]:
        """巡检图谱健康度：校验无悬空 Fact、无孤立 Entity、无空证据 RELATES 边。"""
        graph = self.graph_name
        dangling_facts_row = self.client.run(
            "MATCH (f:Fact {graph: $graph}) "
            "WHERE NOT EXISTS { MATCH (f)-[r]->(c:Chunk {graph: $graph}) WHERE type(r) = 'FROM_CHUNK' } "
            "RETURN count(f) AS cnt",
            {"graph": graph},
        )
        orphan_entities_row = self.client.run(
            "MATCH (e:Entity {graph: $graph}) "
            "WHERE NOT EXISTS { MATCH (e)-[r1]->(c:Chunk {graph: $graph}) WHERE type(r1) = 'APPEARS_IN' } "
            "  AND NOT EXISTS { MATCH (f:Fact {graph: $graph})-[r2]->(e) WHERE type(r2) = 'INVOLVES' } "
            "RETURN count(e) AS cnt",
            {"graph": graph},
        )
        empty_rels_row = self.client.run(
            "MATCH (:Entity {graph: $graph})-[r]->(:Entity {graph: $graph}) "
            "WHERE type(r) = 'RELATES' AND size(coalesce(r.chunk_ids, [])) = 0 "
            "RETURN count(r) AS cnt",
            {"graph": graph},
        )
        return {
            "dangling_facts": int(dangling_facts_row[0]["cnt"]) if dangling_facts_row else 0,
            "orphan_entities": int(orphan_entities_row[0]["cnt"]) if orphan_entities_row else 0,
            "empty_evidence_relations": int(empty_rels_row[0]["cnt"]) if empty_rels_row else 0,
        }
