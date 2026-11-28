"""图谱构建器 —— 全链路 entity_id 主键 + Contextual Chunk + HyperFact 超边写入 Neo4j"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from src.storage.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


def make_entity_id(entity_type: str, name: str) -> str:
    """生成稳定的实体主键：相同名称但不同类型拥有独立 entity_id。"""
    return hashlib.sha256(f"{entity_type or ''}\0{name or ''}".encode("utf-8")).hexdigest()[:32]


def make_fact_id(chunk_id: str, statement: str) -> str:
    """生成稳定的原子事实主键。"""
    return hashlib.sha256(f"{chunk_id or ''}\0{statement or ''}".encode("utf-8")).hexdigest()[:24]


class GraphBuilder:
    """将提取的父子块、实体、原子事实和关系批量写入 Neo4j 超图"""

    BATCH_SIZE = 200

    def __init__(self, client: Neo4jClient):
        self.client = client
        self.graph_name = client.graph_name

    @staticmethod
    def make_entity_id(entity_type: str, name: str) -> str:
        return make_entity_id(entity_type, name)

    @staticmethod
    def make_fact_id(chunk_id: str, statement: str) -> str:
        return make_fact_id(chunk_id, statement)

    # ── 从 JSON 文件构建 ──────────────────────────────────

    def build_from_json(
        self,
        entities_path: str | Path,
        relations_path: str | Path,
        chunks_path: str | Path = None,
        clear_first: bool = False,
    ):
        """从提取结果 JSON 文件构建 Neo4j 图谱"""
        if clear_first:
            self.client.clear_graph()

        self.client.init_schema()

        entities = self._load_json(entities_path)
        relations = self._load_json(relations_path)
        chunks = self._load_json(chunks_path) if chunks_path else []

        logger.info("Building graph: %d entities, %d relations, %d chunks", len(entities), len(relations), len(chunks))

        self.write_document(chunks, entities, relations)

        logger.info("Graph build complete")

    def write_document(
        self,
        chunks: list[dict],
        entities: list[dict],
        relations: list[dict],
        *,
        facts: list[dict] | None = None,
        child_chunks: list[dict] | None = None,
        doc_version: int = 1,
        is_active: bool = True,
    ):
        """原子提交一个文档的父子 Chunk、实体、HyperFact 事实与关系写入（支持 doc_version / is_active 隔离）。"""
        prepared_entities: list[dict] = []
        batch_type_name_to_id: dict[tuple[str, str], str] = {}
        batch_chunk_name_to_ids: dict[tuple[str, str], set[str]] = {}
        batch_name_to_ids: dict[str, set[str]] = {}
        batch_ids: set[str] = set()

        for entity in entities:
            item = dict(entity)
            name = item.get("name", "")
            etype = item.get("type", "")
            if not item.get("entity_id"):
                item["entity_id"] = make_entity_id(etype, name)
            item.setdefault("canonical_type", etype)
            item.setdefault("context_definition", "")
            prepared_entities.append(item)
            eid = item["entity_id"]
            batch_ids.add(eid)
            if name:
                batch_type_name_to_id[(etype, name)] = eid
                batch_name_to_ids.setdefault(name, set()).add(eid)
                if item.get("chunk_id"):
                    batch_chunk_name_to_ids.setdefault((str(item["chunk_id"]), name), set()).add(eid)

        existing_type_name_to_id: dict[tuple[str, str], str] = {}
        existing_name_to_ids: dict[str, set[str]] = {}
        existing_ids: set[str] = set()
        if hasattr(self.client, "run"):
            for row in self.client.run(
                "MATCH (e:Entity {graph: $graph}) RETURN e.entity_id AS entity_id, e.name AS name, e.type AS type",
                {"graph": self.graph_name},
            ):
                ename = row.get("name")
                etype = row.get("type", "")
                eid = row.get("entity_id") or make_entity_id(etype, ename or "")
                existing_ids.add(eid)
                if ename:
                    existing_type_name_to_id[(etype, ename)] = eid
                    existing_name_to_ids.setdefault(ename, set()).add(eid)

        known_type_name_to_id = {**existing_type_name_to_id, **batch_type_name_to_id}
        known_name_to_ids: dict[str, set[str]] = {}
        for nm, id_set in existing_name_to_ids.items():
            known_name_to_ids.setdefault(nm, set()).update(id_set)
        for nm, id_set in batch_name_to_ids.items():
            known_name_to_ids.setdefault(nm, set()).update(id_set)
        known_ids = existing_ids | batch_ids

        def _resolve_endpoint_id(explicit_id: str | None, name: str, etype: str = "", chunk_id: str = "") -> str | None:
            if explicit_id and explicit_id in known_ids:
                return explicit_id
            if etype:
                return known_type_name_to_id.get((etype, name))
            if chunk_id and (chunk_id, name) in batch_chunk_name_to_ids:
                chunk_cands = sorted(batch_chunk_name_to_ids[(chunk_id, name)])
                if len(chunk_cands) == 1:
                    return chunk_cands[0]
            cands = sorted(known_name_to_ids.get(name) or ())
            if len(cands) == 1:
                return cands[0]
            if len(cands) > 1:
                logger.warning("实体名 '%s' 未指定类型且存在多个 entity_id=%s，回退取首个匹配 %s", name, cands, cands[0])
                return cands[0]
            return None

        prepared_relations: list[dict] = []
        missing: set[str] = set()
        for rel in relations:
            r_item = dict(rel)
            rel_cid = str(r_item.get("chunk_id") or "")
            src_id = _resolve_endpoint_id(
                r_item.get("source_entity_id"),
                r_item.get("source", ""),
                r_item.get("source_type", ""),
                rel_cid,
            )
            tgt_id = _resolve_endpoint_id(
                r_item.get("target_entity_id"),
                r_item.get("target", ""),
                r_item.get("target_type", ""),
                rel_cid,
            )
            if not src_id or src_id not in known_ids:
                if r_item.get("source"):
                    missing.add(r_item["source"])
            if not tgt_id or tgt_id not in known_ids:
                if r_item.get("target"):
                    missing.add(r_item["target"])
            r_item["source_entity_id"] = src_id
            r_item["target_entity_id"] = tgt_id
            quals = r_item.get("qualifiers")
            r_item["qualifiers_json"] = (
                json.dumps(quals, ensure_ascii=False, sort_keys=True) if isinstance(quals, dict) and quals else ""
            )
            prepared_relations.append(r_item)

        if missing:
            raise ValueError(f"关系端点不在本批实体中，拒绝写入: {sorted(missing)[:10]}")

        chunk_doc_map = {
            c.get("chunk_id"): c.get("document_id", "")
            for c in list(chunks) + list(child_chunks or [])
            if c.get("chunk_id")
        }
        prepared_facts: list[dict] = []
        fact_entity_links: list[dict] = []
        for fact in facts or []:
            f_item = dict(fact)
            stmt = f_item.get("statement", "")
            cid = f_item.get("chunk_id", "")
            if not stmt:
                continue
            fid = f_item.get("fact_id") or make_fact_id(cid, stmt)
            f_item["fact_id"] = fid
            f_item["document_id"] = f_item.get("document_id") or chunk_doc_map.get(cid, "")
            f_item["doc_version"] = int(f_item.get("doc_version") or doc_version)
            f_item["is_active"] = bool(f_item["is_active"]) if "is_active" in f_item else bool(is_active)
            quals = f_item.get("qualifiers")
            f_item["qualifiers_json"] = (
                json.dumps(quals, ensure_ascii=False, sort_keys=True) if isinstance(quals, dict) and quals else ""
            )
            f_item.setdefault("evidence", stmt)
            f_item.setdefault("confidence", 1.0)
            prepared_facts.append(f_item)

            explicit_eids = list(f_item.get("entity_ids") or [])
            if explicit_eids:
                for eid in explicit_eids:
                    if eid in known_ids:
                        fact_entity_links.append({"fact_id": fid, "entity_id": eid})
            else:
                for ref in f_item.get("entities") or []:
                    if isinstance(ref, dict):
                        eid = _resolve_endpoint_id(ref.get("entity_id"), ref.get("name", ""), ref.get("type", ""))
                        if eid:
                            fact_entity_links.append({"fact_id": fid, "entity_id": eid})
                    else:
                        for eid in sorted(known_name_to_ids.get(str(ref)) or ()):
                            if eid in known_ids:
                                fact_entity_links.append({"fact_id": fid, "entity_id": eid})

        all_chunks = [
            {**self._normalize_chunk_dict(c, default_level="parent"), "doc_version": int(c.get("doc_version") or doc_version), "is_active": bool(c["is_active"]) if "is_active" in c else bool(is_active)}
            for c in chunks
        ]
        normalized_children = [
            {**self._normalize_chunk_dict(c, default_level="child"), "doc_version": int(c.get("doc_version") or doc_version), "is_active": bool(c["is_active"]) if "is_active" in c else bool(is_active)}
            for c in (child_chunks or [])
        ]
        all_chunks.extend(normalized_children)

        statements = self._document_statements(
            all_chunks,
            prepared_entities,
            prepared_relations,
            facts=prepared_facts,
            fact_entity_links=fact_entity_links,
            child_chunks=normalized_children,
        )
        self.client.execute_write_batch(statements)
        try:
            from src.retrieval.hybrid_search import bump_graph_version

            bump_graph_version(self.graph_name)
        except Exception:
            pass

    @staticmethod
    def _normalize_chunk_dict(chunk: dict, *, default_level: str) -> dict:
        item = dict(chunk)
        item.setdefault("level", default_level)
        item.setdefault("parent_chunk_id", "")
        item.setdefault("section_path", "")
        item.setdefault("contextual_text", item.get("text", ""))
        item.setdefault("char_start", 0)
        item.setdefault("char_end", 0)
        item.setdefault("contains_table", False)
        return item

    def _document_statements(
        self,
        chunks: list[dict],
        entities: list[dict],
        relations: list[dict],
        *,
        facts: list[dict] | None = None,
        fact_entity_links: list[dict] | None = None,
        child_chunks: list[dict] | None = None,
    ):
        statements = []
        chunk_cypher = """
        UNWIND $batch AS item
        MERGE (c:Chunk {chunk_id: item.chunk_id, graph: $graph})
        SET c.text = item.text, c.source_doc = item.source_doc,
            c.document_id = item.document_id, c.position = item.position,
            c.level = item.level, c.parent_chunk_id = item.parent_chunk_id,
            c.section_path = item.section_path, c.contextual_text = item.contextual_text,
            c.char_start = item.char_start, c.char_end = item.char_end,
            c.contains_table = item.contains_table,
            c.doc_version = coalesce(item.doc_version, 1),
            c.is_active = coalesce(item.is_active, true),
            c.graph = $graph
        """
        for batch in self._batches(chunks):
            statements.append((chunk_cypher, {"batch": batch, "graph": self.graph_name}))

        child_edges = """
        UNWIND $batch AS item
        MATCH (child:Chunk {chunk_id: item.chunk_id, graph: $graph})
        MATCH (parent:Chunk {chunk_id: item.parent_chunk_id, graph: $graph})
        MERGE (child)-[:CHILD_OF]->(parent)
        """
        for batch in self._batches([c for c in (child_chunks or []) if c.get("parent_chunk_id")]):
            statements.append((child_edges, {"batch": batch, "graph": self.graph_name}))

        entity_cypher = """
        UNWIND $batch AS item
        MERGE (e:Entity {entity_id: item.entity_id, graph: $graph})
        SET e.embedding = CASE WHEN coalesce(e.description, '') <> coalesce(item.description, '') THEN null ELSE e.embedding END,
            e.name = item.name, e.type = item.type, e.canonical_type = item.canonical_type,
            e.description = item.description, e.context_definition = item.context_definition,
            e.aliases = item.aliases, e.graph = $graph
        """
        for batch in self._batches(entities):
            statements.append((entity_cypher, {"batch": batch, "graph": self.graph_name}))

        entity_edges = """
        UNWIND $batch AS item
        MATCH (e:Entity {entity_id: item.entity_id, graph: $graph})
        MATCH (c:Chunk {chunk_id: item.chunk_id, graph: $graph})
        MERGE (e)-[:APPEARS_IN]->(c)
        """
        for batch in self._batches([e for e in entities if e.get("chunk_id")]):
            statements.append((entity_edges, {"batch": batch, "graph": self.graph_name}))

        relation_cypher = """
        UNWIND $batch AS item
        MATCH (src:Entity {entity_id: item.source_entity_id, graph: $graph})
        MATCH (tgt:Entity {entity_id: item.target_entity_id, graph: $graph})
        MERGE (src)-[r:RELATES {type: item.relation_type}]->(tgt)
        SET r.evidence = item.evidence,
            r.qualifiers_json = item.qualifiers_json,
            r.chunk_ids = CASE WHEN item.chunk_id IN coalesce(r.chunk_ids, []) THEN r.chunk_ids
                               ELSE coalesce(r.chunk_ids, []) + item.chunk_id END
        """
        for batch in self._batches(relations):
            statements.append((relation_cypher, {"batch": batch, "graph": self.graph_name}))

        if facts:
            fact_cypher = """
            UNWIND $batch AS item
            MERGE (f:Fact {fact_id: item.fact_id, graph: $graph})
            SET f.statement = item.statement, f.evidence = item.evidence,
                f.qualifiers_json = item.qualifiers_json, f.chunk_id = item.chunk_id,
                f.document_id = item.document_id, f.confidence = item.confidence,
                f.doc_version = coalesce(item.doc_version, 1),
                f.is_active = coalesce(item.is_active, true),
                f.graph = $graph
            """
            for batch in self._batches(facts):
                statements.append((fact_cypher, {"batch": batch, "graph": self.graph_name}))

            fact_chunk_edges = """
            UNWIND $batch AS item
            MATCH (f:Fact {fact_id: item.fact_id, graph: $graph})
            MATCH (c:Chunk {chunk_id: item.chunk_id, graph: $graph})
            MERGE (f)-[:FROM_CHUNK]->(c)
            """
            for batch in self._batches([f for f in facts if f.get("chunk_id")]):
                statements.append((fact_chunk_edges, {"batch": batch, "graph": self.graph_name}))

        if fact_entity_links:
            fact_entity_edges = """
            UNWIND $batch AS item
            MATCH (f:Fact {fact_id: item.fact_id, graph: $graph})
            MATCH (e:Entity {entity_id: item.entity_id, graph: $graph})
            MERGE (f)-[:INVOLVES]->(e)
            """
            for batch in self._batches(fact_entity_links):
                statements.append((fact_entity_edges, {"batch": batch, "graph": self.graph_name}))

        return statements

    # ── 实体消歧后的合并操作 ──────────────────────────────

    def merge_aliases(self, canonical: str, aliases: list[str]):
        """旧版物理合并接口已废除（模块 5 采用非破坏性 [:SYNONYM_OF] 同义边）"""
        raise RuntimeError("自动合并已禁用：需要先实现来源及关系属性的安全迁移")

    def create_is_a_relation(
        self,
        child: str,
        parent: str,
        *,
        child_entity_id: str | None = None,
        parent_entity_id: str | None = None,
    ):
        """创建上下位关系（同一 graph 内，优先按 entity_id 精确锚定）。"""
        if child_entity_id and parent_entity_id:
            cypher = """
            MATCH (child:Entity {entity_id: $child_id, graph: $graph})
            MATCH (parent:Entity {entity_id: $parent_id, graph: $graph})
            MERGE (child)-[:IS_A]->(parent)
            """
            self.client.execute_write(
                cypher,
                {"child_id": child_entity_id, "parent_id": parent_entity_id, "graph": self.graph_name},
            )
            return
        cypher = """
        MATCH (child:Entity {name: $child, graph: $graph})
        MATCH (parent:Entity {name: $parent, graph: $graph})
        MERGE (child)-[:IS_A]->(parent)
        """
        self.client.execute_write(cypher, {"child": child, "parent": parent, "graph": self.graph_name})

    # ── 辅助 ────────────────────────────────────────────────

    @staticmethod
    def _load_json(path: str | Path) -> list[dict]:
        p = Path(path)
        if not p.exists():
            logger.warning("File not found: %s", p)
            return []
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _batches(items: list, size: int = None):
        size = size or GraphBuilder.BATCH_SIZE
        for i in range(0, len(items), size):
            yield items[i:i + size]
