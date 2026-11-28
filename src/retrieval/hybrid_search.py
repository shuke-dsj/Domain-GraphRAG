"""混合检索引擎 —— HippoRAG 2（Contextual Chunk + Fact + 识别记忆 + 本地 PPR）与兼容回退"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Iterable

import numpy as np

from src.retrieval.atomic_tools import AtomicTools
from src.retrieval.bm25 import BM25Index, tokenize_mixed_zh_en
from src.retrieval.ppr_engine import PersonalizedPageRankEngine, RecognitionMemoryFilter
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager

logger = logging.getLogger(__name__)

# 图谱拓扑/BM25/PPR 读快照版本号（写入、删除或同义边变更时立即递增失效，零脏读）
_GRAPH_VERSION_LOCK = threading.Lock()
_GRAPH_VERSIONS: dict[str, int] = {}


def bump_graph_version(graph_name: str) -> None:
    with _GRAPH_VERSION_LOCK:
        _GRAPH_VERSIONS[graph_name] = _GRAPH_VERSIONS.get(graph_name, 0) + 1


def get_graph_version(graph_name: str) -> int:
    with _GRAPH_VERSION_LOCK:
        return _GRAPH_VERSIONS.get(graph_name, 0)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """多路召回结果 RRF（Reciprocal Rank Fusion）融合打分。"""
    scores: dict[str, float] = {}
    if not ranked_lists:
        return scores
    w_list = weights if (weights and len(weights) == len(ranked_lists)) else [1.0] * len(ranked_lists)
    for r_list, w in zip(ranked_lists, w_list):
        seen: set[str] = set()
        rank = 0
        for item_id in r_list:
            if not item_id or item_id in seen:
                continue
            seen.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + float(w) / (k + rank)
    return scores


class HybridSearchEngine:
    """混合检索：优先执行 HippoRAG 2（双路召回 + RRF + 识别记忆 + PPR + Small-to-Big）；
    当图谱仅含旧版实体数据或处于纯实体 mock 环境时自动回退至实体+子图模式。
    """

    def __init__(
        self,
        client: Neo4jClient,
        vector_index: VectorIndexManager,
        default_hop_depth: int = 2,
        top_k_entities: int = 5,
    ):
        self.client = client
        self.vector_index = vector_index
        self.tools = AtomicTools(client)
        self.default_hop_depth = default_hop_depth
        self.top_k_entities = top_k_entities
        self.recognition_filter = RecognitionMemoryFilter()
        self.last_mode = "uninitialized"
        self.last_metrics: dict[str, float | int] = {}
        self._snapshot_lock = threading.Lock()
        self._snapshot_cache: dict[str, tuple[int, float, dict]] = {}

    def _supports_hipporag2(self) -> bool:
        return (
            hasattr(self.client, "run")
            and hasattr(self.vector_index, "search_similar_chunks")
            and hasattr(self.vector_index, "search_similar_facts")
        )

    def search(
        self,
        query: str,
        hop_depth: int = None,
        *,
        top_k: int = 10,
        reranker=None,
        llm=None,
        intent: str = "local",
    ) -> list[dict]:
        """执行混合检索：优先走 HippoRAG 2 流水线，无 Chunk/Fact 数据或旧环境自动兼容回退。"""
        if self._supports_hipporag2():
            try:
                hippo_results = self.search_hipporag2(query, top_k=top_k, reranker=reranker, llm=llm, intent=intent)
                if hippo_results:
                    return hippo_results
            except Exception as exc:
                logger.warning("HippoRAG 2 retrieval fell back to entity graph mode: %s", type(exc).__name__)

        return self._search_legacy_entity_graph(query, hop_depth=hop_depth)

    # ── HippoRAG 2 主检索流水线 ────────────────────────────────

    @staticmethod
    def _build_dense_matrix(
        rows: list[dict], id_key: str, *, max_rows: int = 20000
    ) -> tuple[list[str], np.ndarray] | None:
        """将快照内预存的节点向量归一化为连续 float32 矩阵（供 0-IO 并发余弦打分）。"""
        if not rows or len(rows) > max_rows:
            return None
        ids: list[str] = []
        vecs: list[np.ndarray] = []
        dim: int | None = None
        for r in rows:
            item_id = r.get(id_key)
            emb = r.get("embedding")
            if not item_id or not emb:
                continue
            arr = np.asarray(emb, dtype=np.float32)
            if arr.ndim != 1 or arr.size == 0:
                continue
            if dim is None:
                dim = int(arr.size)
            elif int(arr.size) != dim:
                continue
            norm = float(np.linalg.norm(arr))
            if norm <= 0.0:
                continue
            ids.append(item_id)
            vecs.append(arr / norm)
        if not vecs:
            return None
        return ids, np.vstack(vecs).astype(np.float32, copy=False)

    @staticmethod
    def _search_dense_matrix(
        matrix_entry: tuple[list[str], np.ndarray],
        query_vec: np.ndarray,
        id_field: str,
        top_k: int,
    ) -> list[dict]:
        """在内存快照向量矩阵上执行单次 BLAS 余弦相似度排序。"""
        ids, mat = matrix_entry
        if not ids or mat.shape[1] != query_vec.shape[0]:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm
        scores = mat @ q
        k = min(max(1, int(top_k)), len(ids))
        if len(ids) > k:
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]
        return [{id_field: ids[int(i)], "score": float(scores[int(i)])} for i in top_idx]

    def _get_graph_snapshot(self, graph: str, *, ttl_seconds: float = 300.0) -> dict | None:
        """获取线程安全的图谱只读快照（事件驱动失效 + 300s 兜底 TTL，仅拉取 is_active=true 节点）。"""
        version = get_graph_version(graph)
        now = time.monotonic()
        with self._snapshot_lock:
            cached = self._snapshot_cache.get(graph)
            if cached is not None:
                c_ver, c_ts, snap = cached
                if c_ver == version and (now - c_ts) < ttl_seconds:
                    return snap

            chunk_rows = self.client.run(
                "MATCH (c:Chunk {graph: $graph}) "
                "WHERE coalesce(properties(c)['is_active'], true) = true "
                "RETURN c.chunk_id AS chunk_id, c.text AS text, "
                "coalesce(properties(c)['contextual_text'], c.text) AS contextual_text, "
                "coalesce(properties(c)['level'], 'parent') AS level, "
                "coalesce(properties(c)['parent_chunk_id'], '') AS parent_chunk_id, "
                "coalesce(properties(c)['section_path'], '') AS section_path, "
                "c.source_doc AS source_doc, "
                "properties(c)['embedding'] AS embedding",
                {"graph": graph},
            )
            if not chunk_rows:
                return None

            chunk_matrix = self._build_dense_matrix(chunk_rows, "chunk_id")
            chunks_by_id = {
                c["chunk_id"]: {k: v for k, v in c.items() if k != "embedding"}
                for c in chunk_rows
                if c.get("chunk_id")
            }

            fact_rows = self.client.run(
                "MATCH (f:Fact {graph: $graph}) "
                "WHERE coalesce(properties(f)['is_active'], true) = true "
                "RETURN f.fact_id AS fact_id, f.statement AS statement, "
                "f.evidence AS evidence, f.chunk_id AS chunk_id, "
                "properties(f)['embedding'] AS embedding",
                {"graph": graph},
            )
            fact_matrix = self._build_dense_matrix(fact_rows, "fact_id")
            facts_by_id = {
                f["fact_id"]: {k: v for k, v in f.items() if k != "embedding"}
                for f in fact_rows
                if f.get("fact_id")
            }

            entity_rows = self.client.run(
                "MATCH (e:Entity {graph: $graph}) "
                "RETURN coalesce(e.entity_id, e.name) AS entity_id, e.name AS name, "
                "e.type AS type, coalesce(e.description, '') AS description, "
                "coalesce(properties(e)['context_definition'], '') AS context_definition, "
                "properties(e)['embedding'] AS embedding",
                {"graph": graph},
            )
            entity_matrix = self._build_dense_matrix(entity_rows, "entity_id")
            entity_name_by_id = {e["entity_id"]: e.get("name", "") for e in entity_rows if e.get("entity_id")}

            bm25_chunks = BM25Index().fit(
                [{"id": cid, "text": c.get("contextual_text") or c.get("text") or ""} for cid, c in chunks_by_id.items()],
                text_key="text",
                id_key="id",
            )
            bm25_facts = (
                BM25Index().fit(
                    [{"id": fid, "text": f.get("statement") or ""} for fid, f in facts_by_id.items()],
                    text_key="text",
                    id_key="id",
                )
                if facts_by_id
                else None
            )
            bm25_entities = BM25Index().fit(
                [
                    {
                        "id": e["entity_id"],
                        "text": f"{e.get('name', '')} {e.get('description', '')} {e.get('context_definition', '')}",
                    }
                    for e in entity_rows
                    if e.get("entity_id")
                ],
                text_key="text",
                id_key="id",
            )
            ppr_engine = PersonalizedPageRankEngine().load_from_neo4j(self.client)

            snap = {
                "chunks_by_id": chunks_by_id,
                "facts_by_id": facts_by_id,
                "entity_name_by_id": entity_name_by_id,
                "chunk_matrix": chunk_matrix,
                "fact_matrix": fact_matrix,
                "entity_matrix": entity_matrix,
                "bm25_chunks": bm25_chunks,
                "bm25_facts": bm25_facts,
                "bm25_entities": bm25_entities,
                "ppr_engine": ppr_engine,
            }
            self._snapshot_cache[graph] = (version, now, snap)
            return snap

    def _search_neo4j_fulltext(self, index_name: str, query: str, *, top_k: int, graph: str, id_col: str) -> list[dict]:
        """当图谱规模超过内存阈值时回退至 Neo4j 原生 FULLTEXT INDEX。"""
        tokens = tokenize_mixed_zh_en(query)
        ft_query = " OR ".join(re.sub(r'[+\-&|!(){}\[\]^"~*?:\\/]', " ", t).strip() for t in tokens[:10] if t.strip())
        if not ft_query:
            return []
        try:
            rows = self.client.run(
                f"CALL db.index.fulltext.queryNodes('{index_name}', $q, {{limit: $limit}}) "
                "YIELD node, score "
                "WHERE node.graph = $graph AND coalesce(properties(node)['is_active'], true) = true "
                f"RETURN node.{id_col} AS id, score",
                {"q": ft_query, "limit": max(top_k * 3, 20), "graph": graph},
            )
            return rows[:top_k]
        except Exception:
            return []

    def search_hipporag2(
        self,
        query: str,
        *,
        top_k: int = 10,
        reranker=None,
        llm=None,
        intent: str = "local",
    ) -> list[dict]:
        """双路 Contextual Chunk + Fact 召回 -> RRF -> 识别记忆过滤 -> 本地稀疏 PPR -> Small-to-Big 父块回填。"""
        graph = self.client.graph_name
        snap = self._get_graph_snapshot(graph)
        if not snap:
            return []

        recall_k = max(top_k * 2, 24) if intent == "global" else max(top_k * 2, 12)
        fact_pool_k = 12 if intent == "global" else 8

        chunks_by_id = snap["chunks_by_id"]
        facts_by_id = snap["facts_by_id"]
        entity_name_by_id = snap["entity_name_by_id"]
        chunk_matrix = snap.get("chunk_matrix")
        fact_matrix = snap.get("fact_matrix")
        entity_matrix = snap.get("entity_matrix")
        bm25_chunks_idx = snap["bm25_chunks"]
        bm25_facts_idx = snap["bm25_facts"]
        bm25_ent_idx = snap["bm25_entities"]
        ppr_engine = snap["ppr_engine"]

        query_vec: np.ndarray | None = None
        if (chunk_matrix or fact_matrix or entity_matrix) and hasattr(self.vector_index, "_encode_query"):
            try:
                query_vec = self.vector_index._encode_query(query)
            except Exception as exc:
                logger.warning("Single-pass query encode failed, fallback to Neo4j vector query: %s", type(exc).__name__)
                query_vec = None

        # 1. Chunk 双路召回：Contextual Dense + 中英混合 BM25（超规模自动回退原生索引）
        dense_chunks = []
        if query_vec is not None and chunk_matrix is not None:
            dense_chunks = self._search_dense_matrix(
                chunk_matrix, query_vec, "chunk_id", recall_k
            )
        if not dense_chunks:
            try:
                dense_chunks = self.vector_index.search_similar_chunks(
                    query, top_k=recall_k, graph_name=graph
                )
            except Exception as exc:
                logger.warning("Chunk vector search degraded: %s", type(exc).__name__)

        bm25_chunk_hits = (
            bm25_chunks_idx.search(query, top_k=recall_k)
            if chunk_matrix is not None or len(chunks_by_id) <= 20000
            else (self._search_neo4j_fulltext("chunk_text_fulltext", query, top_k=recall_k, graph=graph, id_col="chunk_id") or bm25_chunks_idx.search(query, top_k=recall_k))
        )

        chunk_rrf = reciprocal_rank_fusion(
            [
                [c.get("chunk_id") for c in dense_chunks if c.get("chunk_id")],
                [c.get("id") for c in bm25_chunk_hits if c.get("id")],
            ],
            weights=[1.0, 1.0],
        )

        # 2. Fact 双路召回 + 识别记忆过滤
        filtered_facts: list[dict] = []
        if facts_by_id and bm25_facts_idx is not None:
            dense_facts = []
            if query_vec is not None and fact_matrix is not None:
                dense_facts = self._search_dense_matrix(
                    fact_matrix, query_vec, "fact_id", recall_k
                )
            if not dense_facts:
                try:
                    dense_facts = self.vector_index.search_similar_facts(
                        query, top_k=recall_k, graph_name=graph
                    )
                except Exception as exc:
                    logger.warning("Fact vector search degraded: %s", type(exc).__name__)

            bm25_fact_hits = (
                bm25_facts_idx.search(query, top_k=recall_k)
                if fact_matrix is not None or len(facts_by_id) <= 20000
                else (self._search_neo4j_fulltext("fact_text_fulltext", query, top_k=recall_k, graph=graph, id_col="fact_id") or bm25_facts_idx.search(query, top_k=recall_k))
            )

            fact_rrf = reciprocal_rank_fusion(
                [
                    [f.get("fact_id") for f in dense_facts if f.get("fact_id")],
                    [f.get("id") for f in bm25_fact_hits if f.get("id")],
                ],
                weights=[1.0, 1.0],
            )
            ranked_fact_ids = sorted(fact_rrf.keys(), key=lambda fid: fact_rrf[fid], reverse=True)
            fact_candidates = [
                {**facts_by_id[fid], "rrf_score": fact_rrf[fid]}
                for fid in ranked_fact_ids
                if fid in facts_by_id
            ]
            filtered_facts = self.recognition_filter.filter_facts(
                query,
                fact_candidates,
                top_k=fact_pool_k,
                reranker=reranker,
                llm=llm,
            )

        # 3. 实体辅助种子召回（向量 + BM25）
        dense_entities = []
        if query_vec is not None and entity_matrix is not None:
            dense_entities = [
                {
                    "entity_id": item["entity_id"],
                    "name": entity_name_by_id.get(item["entity_id"], ""),
                    "score": item["score"],
                }
                for item in self._search_dense_matrix(
                    entity_matrix, query_vec, "entity_id", self.top_k_entities
                )
            ]
        if not dense_entities:
            try:
                dense_entities = self.vector_index.search_similar_entities(
                    query, top_k=self.top_k_entities, graph_name=graph
                )
                if len(dense_entities) < self.top_k_entities:
                    dense_entities = self.vector_index.search_similar_entities_fallback(
                        query, top_k=self.top_k_entities, graph_name=graph
                    )
            except Exception:
                dense_entities = []

        bm25_ent_hits = bm25_ent_idx.search(query, top_k=self.top_k_entities)

        entity_rrf = reciprocal_rank_fusion(
            [
                [e.get("entity_id") or e.get("name") for e in dense_entities if (e.get("entity_id") or e.get("name"))],
                [e.get("id") for e in bm25_ent_hits if e.get("id")],
            ],
            weights=[0.9, 1.0],
        )

        # 4. 本地稀疏矩阵 PPR 多跳扩散
        seed_weights: dict[str, float] = {}
        for idx, fact in enumerate(filtered_facts):
            weight = float(fact.get("recognition_score") or fact.get("rrf_score") or 1.0)
            seed_weights[f"fact:{fact['fact_id']}"] = max(0.2, weight * (1.2 if idx < 3 else 0.8))

        for eid, er_score in sorted(entity_rrf.items(), key=lambda x: x[1], reverse=True)[: self.top_k_entities]:
            seed_weights[f"entity:{eid}"] = max(0.15, er_score * 10.0)

        for cid, cr_score in sorted(chunk_rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]:
            seed_weights[f"chunk:{cid}"] = max(0.1, cr_score * 8.0)

        ppr_scores = ppr_engine.run_ppr(seed_weights, damping=0.55) if seed_weights else {}

        # 5. Small-to-Big：汇聚子块 / Fact 信号到父块，保留最完整原文与事实支撑
        parent_scores: dict[str, float] = {}
        parent_facts: dict[str, list[str]] = {}
        parent_entities: dict[str, list[str]] = {}

        all_candidate_cids = set(chunk_rrf.keys())
        for node_id in ppr_scores:
            if node_id.startswith("chunk:"):
                all_candidate_cids.add(node_id.split(":", 1)[1])

        for cid in all_candidate_cids:
            c_info = chunks_by_id.get(cid)
            if not c_info:
                continue
            target_pid = c_info.get("parent_chunk_id") or cid
            if target_pid not in chunks_by_id:
                target_pid = cid
            combined = float(chunk_rrf.get(cid, 0.0)) * 4.0 + float(ppr_scores.get(f"chunk:{cid}", 0.0)) * 3.0
            if combined > parent_scores.get(target_pid, 0.0):
                parent_scores[target_pid] = combined

        for fact in filtered_facts:
            fcid = fact.get("chunk_id", "")
            c_info = chunks_by_id.get(fcid)
            target_pid = (c_info.get("parent_chunk_id") or fcid) if c_info else fcid
            if target_pid not in chunks_by_id:
                continue
            f_ppr = float(ppr_scores.get(f"fact:{fact['fact_id']}", 0.0))
            parent_scores[target_pid] = parent_scores.get(target_pid, 0.0) + f_ppr * 3.0 + float(fact.get("recognition_score", 0.0)) * 0.5
            parent_facts.setdefault(target_pid, []).append(fact.get("statement", ""))

        for eid, er_score in sorted(entity_rrf.items(), key=lambda x: x[1], reverse=True)[: self.top_k_entities]:
            ename = entity_name_by_id.get(eid) or eid
            for pid in parent_scores:
                if ename in (chunks_by_id[pid].get("text") or ""):
                    parent_entities.setdefault(pid, []).append(ename)

        ranked_pids = sorted(parent_scores.keys(), key=lambda pid: parent_scores[pid], reverse=True)[:top_k]
        if not ranked_pids:
            return []

        results: list[dict] = []
        top_entry = next(
            (entity_name_by_id.get(eid, eid) for eid in sorted(entity_rrf, key=entity_rrf.get, reverse=True)),
            "",
        )
        for pid in ranked_pids:
            p_chunk = chunks_by_id[pid]
            facts_text = [s for s in dict.fromkeys(parent_facts.get(pid, [])) if s]
            section_path = p_chunk.get("section_path") or ""
            summary_line = (
                "；".join(facts_text[:3])
                if facts_text
                else f"[{p_chunk.get('source_doc') or '文档'} | {section_path or '正文'}] {(p_chunk.get('text') or '')[:120]}"
            )
            results.append(
                {
                    "path_text": summary_line,
                    "evidence_text": p_chunk.get("contextual_text") or p_chunk.get("text") or "",
                    "entities": parent_entities.get(pid) or ([top_entry] if top_entry else []),
                    "edge_types": ["HYBRID_PPR"],
                    "directions": [True],
                    "evidence_ids": [[pid]],
                    "descriptions": facts_text,
                    "entry_entity": (parent_entities.get(pid) or [top_entry])[0] if (parent_entities.get(pid) or top_entry) else "",
                    "vector_score": round(parent_scores[pid], 6),
                    "ppr_score": round(float(ppr_scores.get(f"chunk:{pid}", 0.0)), 6),
                    "rrf_score": round(float(chunk_rrf.get(pid, 0.0)), 6),
                    "parent_chunk_id": pid,
                    "retrieval_source": "hipporag2_ppr",
                }
            )

        self.last_mode = "hipporag2_ppr"
        self.last_metrics = {
            "chunk_candidates": len(chunk_rrf),
            "fact_seeds": len(filtered_facts),
            "ppr_nodes": ppr_engine.node_count,
            "returned_parents": len(results),
        }
        logger.info(
            "HippoRAG 2 search: chunks=%d fact_seeds=%d ppr_nodes=%d -> %d parents",
            len(chunk_rrf),
            len(filtered_facts),
            ppr_engine.node_count,
            len(results),
        )
        return results

    # ── 兼容旧版实体+图遍历回退路径 ───────────────────────────

    def _search_legacy_entity_graph(self, query: str, hop_depth: int = None) -> list[dict]:
        depth = hop_depth or self.default_hop_depth

        try:
            entry_entities = self._find_entry_entities(query)
        except Exception as exc:
            logger.warning("Vector entry retrieval failed: %s", type(exc).__name__)
            self.last_mode = "keyword_fallback"
            entry_entities = []
        if not entry_entities:
            logger.info("No entry entities found, fallback to keyword search")
            entry_entities = self._keyword_entry_entities(query)
            self.last_mode = "keyword_fallback"

        if not entry_entities:
            return []

        all_paths = []
        seen = set()

        for entity in entry_entities[:self.top_k_entities]:
            entity_name = entity["name"]
            entity_score = entity.get("score", 0)

            subgraph = self.tools.get_n_hop_neighbors(
                entity_name, depth=depth, limit=30
            )

            for row in subgraph:
                node_chain = row.get("node_chain", [])
                edge_types = row.get("edge_types", [])
                descriptions = row.get("descriptions", [])
                directions = row.get("directions", [])
                path_text = self._path_to_text(node_chain, edge_types, directions)
                forward_key = (tuple(node_chain), tuple(edge_types), tuple(directions))
                reverse_key = (tuple(reversed(node_chain)), tuple(reversed(edge_types)), tuple(not d for d in reversed(directions)))
                path_key = min(forward_key, reverse_key)

                if path_key not in seen:
                    seen.add(path_key)
                    all_paths.append({
                        "path_text": path_text,
                        "entities": node_chain,
                        "edge_types": edge_types,
                        "directions": directions,
                        "evidence_ids": row.get("evidence_ids", []),
                        "descriptions": descriptions,
                        "entry_entity": entity_name,
                        "vector_score": entity_score,
                    })

        logger.info("Hybrid search: %d entry entities -> %d paths", len(entry_entities), len(all_paths))
        return all_paths

    def search_with_context(self, query: str, hop_depth: int = None) -> str:
        """检索并返回拼接后的上下文字符串（可直接传给 LLM answer）"""
        paths = self.search(query, hop_depth)
        if not paths:
            return ""

        lines = []
        for p in paths:
            descs = " | ".join(d for d in p.get("descriptions", []) if d)
            lines.append(f"- {p['path_text']}" + (f" ({descs})" if descs else ""))

        return "\n".join(lines)

    def _find_entry_entities(self, query: str) -> list[dict]:
        """通过向量索引找到与 query 最相关的入口实体"""
        graph_name = self.client.graph_name
        results = self.vector_index.search_similar_entities(
            query, top_k=self.top_k_entities, graph_name=graph_name
        )
        self.last_mode = "neo4j_vector"
        if len(results) < self.top_k_entities:
            results = self.vector_index.search_similar_entities_fallback(
                query, top_k=self.top_k_entities, graph_name=graph_name
            )
            self.last_mode = "memory_vector"
        return results

    def _keyword_entry_entities(self, query: str) -> list[dict]:
        """向量检索失败时的中英混合关键词回退（修复旧版 query.split()[0] 对中文失效问题）"""
        if not query:
            return []
        tokens = [t for t in dict.fromkeys(tokenize_mixed_zh_en(query)) if len(t) >= 2]
        if not tokens:
            tokens = [query.strip()]
        seen_names: set[str] = set()
        merged: list[dict] = []
        for tok in tokens[:6]:
            for r in self.tools.search_entity_by_name(tok, limit=5):
                name = r.get("name")
                if name and name not in seen_names:
                    seen_names.add(name)
                    merged.append({"name": name, "type": r.get("type", ""), "score": 0.5})
                if len(merged) >= self.top_k_entities:
                    return merged
        return merged

    @staticmethod
    def _path_to_text(node_chain: list[str], edge_types: list[str], directions: list[bool] = None) -> str:
        """将图路径转为自然语言短句"""
        if not node_chain:
            return ""

        if len(node_chain) == 1:
            return node_chain[0]

        parts = [node_chain[0]]
        for i, edge in enumerate(edge_types):
            if i + 1 < len(node_chain):
                forward = directions is None or i >= len(directions) or directions[i]
                parts.append(f" -- {edge} --> " if forward else f" <-- {edge} -- ")
                parts.append(node_chain[i + 1])

        return "".join(parts)
