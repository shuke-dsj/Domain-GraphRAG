"""Neo4j Vector Index 管理 —— Entity / Chunk / Fact 多层向量索引、维度门禁与精确回退"""

from __future__ import annotations

from collections import OrderedDict
import inspect
import logging
from pathlib import Path
import re
import threading
import time

import numpy as np

from src.embedding import load_embedding_model
from src.errors import ErrorCode, VectorIndexError
from src.storage.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIM = 384
INDEX_NAME = "entity_description_vector"
CHUNK_INDEX_NAME = "chunk_content_vector"
FACT_INDEX_NAME = "fact_statement_vector"


class VectorIndexManager:
    """管理 Neo4j 向量索引：Entity / Chunk / Fact 创建、更新、维度校验与查询"""

    def __init__(
        self,
        client: Neo4jClient,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        device: str = "cpu",
        *,
        offline_mode: bool = False,
        index_name: str | None = None,
        versioned_index: bool = False,
    ):
        self.client = client
        self.model_name = model_name
        self.device = device
        self.offline_mode = offline_mode
        self._explicit_index_name = index_name
        self._versioned_index = versioned_index
        self._model = None
        self._dim = None
        self._encode_lock = threading.Lock()
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_cache_max = 256
        self._resolved_index_names: dict[str, str] = {}

    def _effective_index_name(self, role: str, preferred: str) -> str:
        return self._resolved_index_names.get(role, preferred)

    def _find_existing_schema_index(self, label: str, prop: str = "embedding") -> dict | None:
        """查找已覆盖指定 (Label, property) 的向量索引（兼容 Neo4j 同 schema 唯一约束）。"""
        try:
            rows = self.client.run(
                "SHOW VECTOR INDEXES YIELD name, labelsOrTypes, properties, state, populationPercent, options "
                "WHERE $label IN coalesce(labelsOrTypes, []) AND $prop IN coalesce(properties, []) "
                "RETURN name, state, populationPercent, options LIMIT 1",
                {"label": label, "prop": prop},
            )
            return rows[0] if rows else None
        except Exception:
            return None

    @staticmethod
    def build_versioned_index_name(model_name: str, dim: int, prefix: str = "entity_vec") -> str:
        """基于模型标识与维度生成合法的 Cypher 向量索引名，避免切换模型后混用索引。"""
        base = Path(model_name).name if ("/" in model_name or "\\" in model_name) else model_name
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", base).strip("_").lower() or "model"
        return f"{prefix}_{slug}_{int(dim)}"

    @property
    def active_index_name(self) -> str:
        if self._explicit_index_name:
            return self._explicit_index_name
        if self._versioned_index:
            return self.build_versioned_index_name(self.model_name, self.dim, prefix="entity_vec")
        return INDEX_NAME

    @property
    def chunk_index_name(self) -> str:
        if self._versioned_index:
            return self.build_versioned_index_name(self.model_name, self.dim, prefix="chunk_vec")
        return CHUNK_INDEX_NAME

    @property
    def fact_index_name(self) -> str:
        if self._versioned_index:
            return self.build_versioned_index_name(self.model_name, self.dim, prefix="fact_vec")
        return FACT_INDEX_NAME

    @property
    def model(self):
        if self._model is None:
            self._model = load_embedding_model(
                self.model_name, self.device, offline_mode=self.offline_mode
            )
        return self._model

    @property
    def dim(self):
        if self._dim is None:
            getter = getattr(self.model, "get_embedding_dimension", None)
            self._dim = getter() if getter else self.model.get_sentence_embedding_dimension()
        return self._dim

    def _encode_query(self, query_text: str) -> np.ndarray:
        """线程安全的查询向量编码（LRU 缓存 + 避免高并发 CPU OpenMP 线程抖动）。"""
        key = f"{self.model_name}\0{query_text}"
        with self._encode_lock:
            cached = self._query_cache.get(key)
            if cached is not None:
                self._query_cache.move_to_end(key)
                return cached
            kwargs = {"normalize_embeddings": True}
            try:
                sig = inspect.signature(self.model.encode)
                if "show_progress_bar" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    kwargs["show_progress_bar"] = False
            except Exception:
                pass
            vec = np.asarray(self.model.encode([query_text], **kwargs)[0], dtype=np.float32)
            self._query_cache[key] = vec
            if len(self._query_cache) > self._query_cache_max:
                self._query_cache.popitem(last=False)
            return vec

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        embeddings = np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        if not np.isfinite(embeddings).all():
            raise VectorIndexError(
                "Embedding 模型输出包含 NaN 或 Inf 非法数值",
                error_code=ErrorCode.INDEX_DIMENSION_MISMATCH,
            )
        if embeddings.ndim != 2 or embeddings.shape[1] != int(self.dim):
            raise VectorIndexError(
                f"Embedding 输出维度不匹配: expected={self.dim}, got={embeddings.shape}",
                error_code=ErrorCode.INDEX_DIMENSION_MISMATCH,
            )
        return embeddings

    def create_index(self):
        """创建 Entity 向量索引并等待进入 ONLINE"""
        return self._create_label_vector_index(self.active_index_name, "Entity")

    def create_chunk_and_fact_indexes(self) -> dict[str, bool]:
        """创建 Chunk 与 Fact 向量索引（用于 HippoRAG 2 双路稠密召回）。"""
        return {
            "chunk": self._create_label_vector_index(self.chunk_index_name, "Chunk", wait=True),
            "fact": self._create_label_vector_index(self.fact_index_name, "Fact", wait=True),
        }

    def _create_label_vector_index(self, target_index: str, label: str, *, wait: bool = True) -> bool:
        cypher = f"""
        CREATE VECTOR INDEX {target_index} IF NOT EXISTS
        FOR (n:{label}) ON (n.embedding)
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: {self.dim},
                `vector.similarity_function`: 'cosine'
            }}
        }}
        """
        try:
            self.client.run(cypher)
            if not wait:
                return True
            ready = self.wait_until_online(timeout=30, index_name=target_index)
            if ready:
                self._resolved_index_names[label.lower()] = target_index
                logger.info("Vector index '%s' (%s) is ONLINE (dim=%s)", target_index, label, self.dim)
            return ready
        except VectorIndexError:
            raise
        except Exception as e:
            existing = self._find_existing_schema_index(label, "embedding")
            if existing and existing.get("name"):
                existing_name = str(existing["name"])
                existing_dim = self._index_dimension(existing.get("options"))
                if existing_dim is not None and int(existing_dim) != int(self.dim):
                    raise VectorIndexError(
                        f"vector index dimension mismatch on {label}.embedding ({existing_name}): "
                        f"index={existing_dim}, model={self.dim}",
                        error_code=ErrorCode.INDEX_DIMENSION_MISMATCH,
                        detail={"index_name": existing_name, "index_dimension": int(existing_dim), "model_dimension": int(self.dim)},
                    ) from e
                ready = True if not wait else self.wait_until_online(timeout=30, index_name=existing_name)
                if ready:
                    self._resolved_index_names[label.lower()] = existing_name
                    logger.info(
                        "Vector index '%s' already covers (%s.embedding, dim=%s); reusing existing index instead of '%s'",
                        existing_name,
                        label,
                        self.dim,
                        target_index,
                    )
                return ready
            logger.warning("Failed to create vector index '%s': %s", target_index, type(e).__name__)
            return False

    def get_index_info(self, index_name: str | None = None) -> dict | None:
        """读取索引状态和维度，精确名缺失时回退检查同 (Label, embedding) 等价索引。"""
        target = index_name or self.active_index_name
        rows = self.client.run(
            "SHOW VECTOR INDEXES YIELD name, state, populationPercent, options "
            "WHERE name = $name RETURN name, state, populationPercent, options",
            {"name": target},
        )
        if rows:
            return rows[0]

        role_label: tuple[str, str] | None = None
        if target == self.chunk_index_name:
            role_label = ("chunk", "Chunk")
        elif target == self.fact_index_name:
            role_label = ("fact", "Fact")
        elif index_name is None or target == self.active_index_name:
            role_label = ("entity", "Entity")

        if role_label is None:
            return None
        role, label = role_label
        existing = self._find_existing_schema_index(label, "embedding")
        if existing and existing.get("name"):
            existing_dim = self._index_dimension(existing.get("options"))
            if existing_dim is None or int(existing_dim) == int(self.dim):
                self._resolved_index_names[role] = str(existing["name"])
            return existing
        return None

    def get_all_index_infos(self) -> dict[str, dict | None]:
        """一次性查询 Entity / Chunk / Fact 三类索引状态与维度。"""
        targets = {
            "entity": ("Entity", self.active_index_name),
            "chunk": ("Chunk", self.chunk_index_name),
            "fact": ("Fact", self.fact_index_name),
        }
        rows = self.client.run(
            "SHOW VECTOR INDEXES YIELD name, labelsOrTypes, properties, state, populationPercent, options "
            "RETURN name, labelsOrTypes, properties, state, populationPercent, options"
        )
        by_name = {r.get("name"): r for r in rows if r.get("name")}
        infos: dict[str, dict | None] = {}
        for role, (label, preferred) in targets.items():
            matched = by_name.get(preferred)
            if matched is None:
                for row in rows:
                    labels = row.get("labelsOrTypes") or []
                    props = row.get("properties") or []
                    if label in labels and "embedding" in props:
                        matched = row
                        row_dim = self._index_dimension(row.get("options"))
                        if row.get("name") and (row_dim is None or int(row_dim) == int(self.dim)):
                            self._resolved_index_names[role] = str(row["name"])
                        break
            infos[role] = matched
        return infos

    def list_legacy_indexes(self) -> list[dict]:
        """列出仍存在于库中的非当前活跃版本化索引或旧固定名索引（可供迁移/清理审计）。"""
        active_names = {self.active_index_name, self.chunk_index_name, self.fact_index_name}
        rows = self.client.run(
            "SHOW VECTOR INDEXES YIELD name, state, options RETURN name, state, options"
        )
        legacy = []
        for r in rows:
            name = r.get("name", "")
            if not name or name in active_names:
                continue
            if name in {INDEX_NAME, CHUNK_INDEX_NAME, FACT_INDEX_NAME} or name.startswith(
                ("entity_vec_", "chunk_vec_", "fact_vec_")
            ):
                legacy.append(r)
        return legacy

    def migrate_legacy_indexes(self, *, drop_legacy: bool = False) -> dict:
        """确保当前版本化 Entity/Chunk/Fact 索引全部 ONLINE；drop_legacy=True 时先清理阻断重建的旧名索引。"""
        legacy_before = self.list_legacy_indexes()
        dropped: list[str] = []
        if drop_legacy and legacy_before:
            for idx in legacy_before:
                idx_name = idx.get("name", "")
                if idx_name and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", idx_name):
                    self.client.run(f"DROP INDEX {idx_name} IF EXISTS")
                    dropped.append(idx_name)
            self._resolved_index_names.clear()
        entity_ok = bool(self.create_index())
        sub = self.create_chunk_and_fact_indexes()
        return {
            "active_indexes": {
                "entity": self._effective_index_name("entity", self.active_index_name),
                "chunk": self._effective_index_name("chunk", self.chunk_index_name),
                "fact": self._effective_index_name("fact", self.fact_index_name),
            },
            "ready": {"entity": entity_ok, **sub},
            "legacy_found": [r.get("name") for r in legacy_before],
            "legacy_dropped": dropped,
        }

    def wait_until_online(self, timeout: float = 30, poll_interval: float = 0.5, *, index_name: str | None = None) -> bool:
        """确认索引 ONLINE 且维度与当前 embedding 模型一致。"""
        deadline = time.monotonic() + max(0, timeout)
        while True:
            info = self.get_index_info(index_name=index_name)
            if info:
                state = str(info.get("state", "")).upper()
                if state == "ONLINE":
                    dimension = self._index_dimension(info.get("options"))
                    if dimension is not None and int(dimension) != int(self.dim):
                        raise VectorIndexError(
                            f"vector index dimension mismatch: index={dimension}, model={self.dim}",
                            error_code=ErrorCode.INDEX_DIMENSION_MISMATCH,
                            detail={"index_dimension": int(dimension), "model_dimension": int(self.dim)},
                        )
                    return True
                if state in {"FAILED", "DROPPED"}:
                    return False
            if time.monotonic() >= deadline:
                return False
            time.sleep(poll_interval)

    @staticmethod
    def _index_dimension(options) -> int | None:
        if not isinstance(options, dict):
            return None
        candidates = (
            options.get("vector.dimensions"),
            options.get("indexConfig.vector.dimensions"),
            (options.get("indexConfig") or {}).get("vector.dimensions")
            if isinstance(options.get("indexConfig"), dict) else None,
        )
        for value in candidates:
            if value is not None:
                return int(value)
        return None

    def embed_and_update_entities(self):
        """为所有缺失向量或模型/维度变更的实体计算并写入向量（按 entity_id 锚定）"""
        graph_name = self.client.graph_name
        rows = self.client.run(
            "MATCH (e:Entity {graph: $graph}) "
            "WHERE e.embedding IS NULL "
            "OR coalesce(properties(e)['embedding_model'], '') <> $model "
            "OR coalesce(properties(e)['embedding_dim'], 0) <> $dim "
            "RETURN e.entity_id AS entity_id, e.name AS name, e.type AS type, e.description AS description",
            {"graph": graph_name, "model": self.model_name, "dim": int(self.dim)},
        )

        if not rows:
            logger.info("No entities need embedding update")
            return

        texts = [(r.get("description") or r.get("name") or "").strip() for r in rows]
        if any(not t for t in texts):
            raise VectorIndexError(
                "存在空名称且空描述的实体，无法计算向量",
                error_code=ErrorCode.INPUT_ERROR,
            )

        logger.info("Computing embeddings for %d entities...", len(rows))
        embeddings = self._encode_texts(texts)

        has_entity_ids = all(bool(r.get("entity_id")) for r in rows)
        if has_entity_ids:
            cypher = """
            UNWIND $batch AS item
            MATCH (e:Entity {entity_id: item.entity_id, graph: $graph})
            SET e.embedding = item.embedding, e.embedding_model = $model, e.embedding_dim = $dim
            """
            batch = [
                {"entity_id": row["entity_id"], "embedding": emb.tolist()}
                for row, emb in zip(rows, embeddings)
            ]
        else:
            cypher = """
            UNWIND $batch AS item
            MATCH (e:Entity {name: item.name, graph: $graph})
            SET e.embedding = item.embedding, e.embedding_model = $model, e.embedding_dim = $dim
            """
            batch = [
                {"name": row["name"], "embedding": emb.tolist()}
                for row, emb in zip(rows, embeddings)
            ]

        self.client.execute_write(
            cypher,
            {"batch": batch, "graph": graph_name, "model": self.model_name, "dim": int(self.dim)},
        )
        logger.info("Updated embeddings for %d entities in graph '%s'", len(batch), graph_name)

    def embed_and_update_chunks(self):
        """为所有缺失向量或模型/维度变更的 Chunk 基于 contextual_text 计算向量。"""
        graph_name = self.client.graph_name
        rows = self.client.run(
            "MATCH (c:Chunk {graph: $graph}) "
            "WHERE c.embedding IS NULL "
            "OR coalesce(properties(c)['embedding_model'], '') <> $model "
            "OR coalesce(properties(c)['embedding_dim'], 0) <> $dim "
            "RETURN c.chunk_id AS chunk_id, coalesce(properties(c)['contextual_text'], c.text) AS content",
            {"graph": graph_name, "model": self.model_name, "dim": int(self.dim)},
        )
        if not rows:
            return
        texts = [(r.get("content") or "").strip() for r in rows]
        valid_pairs = [(r["chunk_id"], t) for r, t in zip(rows, texts) if r.get("chunk_id") and t]
        if not valid_pairs:
            return
        embeddings = self._encode_texts([t for _, t in valid_pairs])
        batch = [{"chunk_id": cid, "embedding": emb.tolist()} for (cid, _), emb in zip(valid_pairs, embeddings)]
        self.client.execute_write(
            """
            UNWIND $batch AS item
            MATCH (c:Chunk {chunk_id: item.chunk_id, graph: $graph})
            SET c.embedding = item.embedding, c.embedding_model = $model, c.embedding_dim = $dim
            """,
            {"batch": batch, "graph": graph_name, "model": self.model_name, "dim": int(self.dim)},
        )
        logger.info("Updated embeddings for %d chunks in graph '%s'", len(batch), graph_name)

    def embed_and_update_facts(self):
        """为所有缺失向量或模型/维度变更的 Fact 计算向量。"""
        graph_name = self.client.graph_name
        rows = self.client.run(
            "MATCH (f:Fact {graph: $graph}) "
            "WHERE f.embedding IS NULL "
            "OR coalesce(properties(f)['embedding_model'], '') <> $model "
            "OR coalesce(properties(f)['embedding_dim'], 0) <> $dim "
            "RETURN f.fact_id AS fact_id, f.statement AS statement",
            {"graph": graph_name, "model": self.model_name, "dim": int(self.dim)},
        )
        if not rows:
            return
        valid_pairs = [(r["fact_id"], (r.get("statement") or "").strip()) for r in rows if r.get("fact_id") and (r.get("statement") or "").strip()]
        if not valid_pairs:
            return
        embeddings = self._encode_texts([s for _, s in valid_pairs])
        batch = [{"fact_id": fid, "embedding": emb.tolist()} for (fid, _), emb in zip(valid_pairs, embeddings)]
        self.client.execute_write(
            """
            UNWIND $batch AS item
            MATCH (f:Fact {fact_id: item.fact_id, graph: $graph})
            SET f.embedding = item.embedding, f.embedding_model = $model, f.embedding_dim = $dim
            """,
            {"batch": batch, "graph": graph_name, "model": self.model_name, "dim": int(self.dim)},
        )
        logger.info("Updated embeddings for %d facts in graph '%s'", len(batch), graph_name)

    def search_similar_entities(
        self,
        query_text: str,
        top_k: int = 10,
        min_score: float = 0.0,
        graph_name: str = "default",
    ) -> list[dict]:
        """向量相似度检索实体 —— 作为图谱遍历的起点"""
        top_k = max(1, min(int(top_k), 100))
        query_embedding = self._encode_query(query_text).tolist()

        target_index = self._effective_index_name("entity", self.active_index_name)
        native_k = max(top_k * 10, 100)
        cypher = f"""
        CALL db.index.vector.queryNodes('{target_index}', $k, $embedding)
        YIELD node, score
        WHERE score >= $min_score AND node.graph = $graph
        RETURN node.entity_id AS entity_id, node.name AS name, node.type AS type, node.description AS description, score
        ORDER BY score DESC
        """
        try:
            return self.client.run(
                cypher,
                {"embedding": query_embedding, "k": native_k, "min_score": min_score, "graph": graph_name},
            )
        except Exception as e:
            logger.warning("Vector search failed (index may not exist): %s", e)
            return []

    def search_similar_entities_fallback(
        self,
        query_text: str,
        top_k: int = 10,
        graph_name: str = "default",
    ) -> list[dict]:
        """向量检索的回退方案：内存计算余弦相似度（无需 Neo4j 向量索引）"""
        query_embedding = self._encode_query(query_text)

        rows = self.client.run(
            "MATCH (e:Entity {graph: $graph}) WHERE e.embedding IS NOT NULL "
            "RETURN e.entity_id AS entity_id, e.name AS name, e.type AS type, e.description AS description, e.embedding AS embedding",
            {"graph": graph_name},
        )

        if not rows:
            return []

        scored = []
        for r in rows:
            emb = np.array(r["embedding"])
            score = float(np.dot(query_embedding, emb))
            scored.append({**r, "score": score})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def search_similar_chunks(
        self,
        query_text: str,
        top_k: int = 10,
        min_score: float = 0.0,
        graph_name: str | None = None,
    ) -> list[dict]:
        """检索相似 Chunk（优先原生索引，不足时回退至当前图精准余弦）。"""
        top_k = max(1, min(int(top_k), 100))
        target_graph = graph_name or self.client.graph_name
        query_vec = self._encode_query(query_text)

        native_k = max(top_k * 10, 100)
        cypher = f"""
        CALL db.index.vector.queryNodes('{self._effective_index_name("chunk", self.chunk_index_name)}', $k, $embedding)
        YIELD node, score
        WHERE score >= $min_score AND node.graph = $graph AND coalesce(node.is_active, true) = true
        RETURN node.chunk_id AS chunk_id, node.text AS text,
               coalesce(properties(node)['contextual_text'], node.text) AS contextual_text,
               coalesce(properties(node)['level'], 'parent') AS level,
               coalesce(properties(node)['parent_chunk_id'], '') AS parent_chunk_id,
               coalesce(properties(node)['section_path'], '') AS section_path,
               node.source_doc AS source_doc, score
        ORDER BY score DESC
        LIMIT $top_k
        """
        try:
            rows = self.client.run(
                cypher,
                {"embedding": query_vec.tolist(), "k": native_k, "min_score": min_score, "graph": target_graph, "top_k": top_k},
            )
            if len(rows) >= top_k:
                return rows
        except Exception:
            rows = []

        fallback_rows = self.client.run(
            "MATCH (c:Chunk {graph: $graph}) WHERE c.embedding IS NOT NULL AND coalesce(properties(c)['is_active'], true) = true "
            "RETURN c.chunk_id AS chunk_id, c.text AS text, "
            "coalesce(properties(c)['contextual_text'], c.text) AS contextual_text, "
            "coalesce(properties(c)['level'], 'parent') AS level, "
            "coalesce(properties(c)['parent_chunk_id'], '') AS parent_chunk_id, "
            "coalesce(properties(c)['section_path'], '') AS section_path, "
            "c.source_doc AS source_doc, c.embedding AS embedding",
            {"graph": target_graph},
        )
        if not fallback_rows:
            return rows

        scored = []
        for r in fallback_rows:
            emb = np.asarray(r["embedding"], dtype=np.float32)
            if emb.shape != query_vec.shape:
                continue
            score = float(np.dot(query_vec, emb))
            if score >= min_score:
                item = {k: v for k, v in r.items() if k != "embedding"}
                item["score"] = score
                scored.append(item)
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def search_similar_facts(
        self,
        query_text: str,
        top_k: int = 10,
        min_score: float = 0.0,
        graph_name: str | None = None,
    ) -> list[dict]:
        """检索相似 Fact 原子事实节点（优先原生索引，不足时回退至当前图精准余弦）。"""
        top_k = max(1, min(int(top_k), 100))
        target_graph = graph_name or self.client.graph_name
        query_vec = self._encode_query(query_text)

        native_k = max(top_k * 10, 100)
        cypher = f"""
        CALL db.index.vector.queryNodes('{self._effective_index_name("fact", self.fact_index_name)}', $k, $embedding)
        YIELD node, score
        WHERE score >= $min_score AND node.graph = $graph AND coalesce(node.is_active, true) = true
        RETURN node.fact_id AS fact_id, node.statement AS statement,
               node.evidence AS evidence, node.chunk_id AS chunk_id, score
        ORDER BY score DESC
        LIMIT $top_k
        """
        try:
            rows = self.client.run(
                cypher,
                {"embedding": query_vec.tolist(), "k": native_k, "min_score": min_score, "graph": target_graph, "top_k": top_k},
            )
            if len(rows) >= top_k:
                return rows
        except Exception:
            rows = []

        fallback_rows = self.client.run(
            "MATCH (f:Fact {graph: $graph}) WHERE f.embedding IS NOT NULL AND coalesce(properties(f)['is_active'], true) = true "
            "RETURN f.fact_id AS fact_id, f.statement AS statement, "
            "f.evidence AS evidence, f.chunk_id AS chunk_id, f.embedding AS embedding",
            {"graph": target_graph},
        )
        if not fallback_rows:
            return rows

        scored = []
        for r in fallback_rows:
            emb = np.asarray(r["embedding"], dtype=np.float32)
            if emb.shape != query_vec.shape:
                continue
            score = float(np.dot(query_vec, emb))
            if score >= min_score:
                item = {k: v for k, v in r.items() if k != "embedding"}
                item["score"] = score
                scored.append(item)
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]
