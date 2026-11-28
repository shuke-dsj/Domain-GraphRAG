"""HippoRAG 2 核心引擎 —— 识别记忆过滤（Recognition Memory）+ 本地稀疏矩阵个性化 PageRank（PPR）"""

from __future__ import annotations

import json
import logging
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix

from src.storage.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


class RecognitionMemoryFilter:
    """HippoRAG 2 在线识别记忆门禁：剔除误召回的伪相关 Fact 种子，阻止噪声沿图扩散。"""

    def filter_facts(
        self,
        query: str,
        candidates: list[dict],
        *,
        top_k: int = 8,
        min_score: float = 0.15,
        relative_ratio: float = 0.55,
        reranker=None,
        llm=None,
    ) -> list[dict]:
        if not candidates:
            return []

        pool = [dict(c) for c in candidates[: max(top_k * 2, 16)]]

        # 1. 若有可用的 Cross-Encoder Reranker（且语种兼容），则使用真实语义打分做精筛
        supports_fn = getattr(reranker, "supports_text", None)
        lang_compatible = True if not callable(supports_fn) else bool(supports_fn(query))
        cross_encoder = getattr(reranker, "model", None) if (reranker is not None and lang_compatible) else None
        if reranker is not None and not lang_compatible:
            logger.warning("RecognitionMemoryFilter skipped incompatible reranker '%s' for CJK query", getattr(reranker, "model_name", ""))
        if cross_encoder is not None:
            try:
                from src.retrieval.reranker import Reranker

                scored_pool = pool[: max(min(top_k, 8), 1)]
                pairs = [(query, str(c.get("statement") or c.get("text") or "")[:180]) for c in scored_pool]
                predict_fn = getattr(reranker, "predict_pairs", None)
                if callable(predict_fn):
                    raw_scores = list(predict_fn(cross_encoder, pairs))
                else:
                    raw_scores = list(cross_encoder.predict(pairs, show_progress_bar=False))
                probs = Reranker.normalize_scores(cross_encoder, raw_scores)
                for item, prob, raw in zip(scored_pool, probs, raw_scores):
                    item["recognition_score"] = float(prob)
                    item["rerank_raw_score"] = float(raw)
                scored_pool.sort(key=lambda x: x["recognition_score"], reverse=True)
                best = scored_pool[0]["recognition_score"]
                floor = min(best * 0.85, max(min_score, best * relative_ratio))
                kept = [c for c in scored_pool if c["recognition_score"] >= floor]
                return (kept or scored_pool[:1])[:top_k]
            except Exception as exc:
                logger.warning("RecognitionMemoryFilter reranker failed, falling back: %s", type(exc).__name__)

        # 2. 若注入了轻量 LLM 识别过滤器（非必需），可做二次语义勾选
        if llm is not None and hasattr(llm, "chat") and len(pool) > 1:
            try:
                lines = "\n".join(
                    f"[{i}] {c.get('statement') or c.get('text', '')}"
                    for i, c in enumerate(pool)
                )
                prompt = (
                    f"问题：{query}\n候选原子事实：\n{lines}\n\n"
                    "请只保留能直接或间接回答该问题的事实编号，输出严格 JSON：{\"keep_indices\": [0, ...]}。"
                )
                raw = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=256)
                cleaned = raw.replace("```json", "").replace("```", "").strip()
                parsed = json.loads(cleaned)
                indices = [
                    idx for idx in (parsed.get("keep_indices") or [])
                    if isinstance(idx, int) and 0 <= idx < len(pool)
                ]
                if indices:
                    return [pool[idx] for idx in dict.fromkeys(indices)][:top_k]
            except Exception as exc:
                logger.debug("RecognitionMemoryFilter LLM check skipped: %s", type(exc).__name__)

        # 3. 无外部模型时，基于已有融合分（rrf_score / score）执行相对+绝对阈值门禁
        scored_key = "score"
        for cand in pool:
            if "rrf_score" in cand:
                cand["recognition_score"] = float(cand["rrf_score"])
            else:
                cand["recognition_score"] = float(cand.get(scored_key, 0.0))

        pool.sort(key=lambda x: x["recognition_score"], reverse=True)
        best = pool[0]["recognition_score"]
        if best <= 0:
            return pool[:top_k]
        floor = max(min_score * best if best < 1.0 else min_score, best * relative_ratio)
        kept = [c for c in pool if c["recognition_score"] >= floor]
        return (kept or pool[:1])[:top_k]


class PersonalizedPageRankEngine:
    """基于 scipy.sparse 的本地内存 PPR 引擎（毫秒级扩散，无需 Neo4j GDS 插件）。

    节点统一使用带前缀的图内全局唯一 ID：
      - `chunk:<chunk_id>`
      - `fact:<fact_id>`
      - `entity:<entity_id>`
    """

    def __init__(self):
        self._node_to_idx: dict[str, int] = {}
        self._idx_to_node: list[str] = []
        self._transition: csr_matrix | None = None

    @property
    def node_count(self) -> int:
        return len(self._idx_to_node)

    def build_from_edges(
        self,
        edges: Iterable[tuple[str, str, float]],
        *,
        bidirectional: bool = True,
    ) -> "PersonalizedPageRankEngine":
        edge_list = list(edges)
        nodes: dict[str, int] = {}
        for u, v, w in edge_list:
            if not u or not v or w <= 0:
                continue
            if u not in nodes:
                nodes[u] = len(nodes)
            if v not in nodes:
                nodes[v] = len(nodes)

        self._node_to_idx = nodes
        self._idx_to_node = [""] * len(nodes)
        for nid, idx in nodes.items():
            self._idx_to_node[idx] = nid

        n = len(nodes)
        if n == 0:
            self._transition = None
            return self

        # 累积边权（支持合并重边并避免除零）
        row_indices: list[int] = []
        col_indices: list[int] = []
        weights: list[float] = []
        out_sums = np.zeros(n, dtype=np.float64)

        for u, v, w in edge_list:
            if not u or not v or w <= 0:
                continue
            iu, iv = nodes[u], nodes[v]
            fw = float(w)
            # 矩阵 M[target, source] 表示从 source -> target 的转移概率
            row_indices.append(iv)
            col_indices.append(iu)
            weights.append(fw)
            out_sums[iu] += fw
            if bidirectional and iu != iv:
                row_indices.append(iu)
                col_indices.append(iv)
                weights.append(fw)
                out_sums[iv] += fw

        if not weights:
            self._transition = None
            return self

        norm_weights = [
            w / out_sums[col] if out_sums[col] > 0 else 0.0
            for w, col in zip(weights, col_indices)
        ]
        self._transition = csr_matrix((norm_weights, (row_indices, col_indices)), shape=(n, n), dtype=np.float64)
        return self

    def load_from_neo4j(self, client: Neo4jClient) -> "PersonalizedPageRankEngine":
        """从 Neo4j 当前 graph 加载超图拓扑构建稀疏转移矩阵。"""
        graph = client.graph_name
        edges: list[tuple[str, str, float]] = []

        # 1. Fact <-> Entity (INVOLVES)
        for r in client.run(
            "MATCH (f:Fact {graph: $graph})-[rel]->(e:Entity {graph: $graph}) "
            "WHERE type(rel) = 'INVOLVES' "
            "RETURN f.fact_id AS fid, coalesce(e.entity_id, e.name) AS eid",
            {"graph": graph},
        ):
            if r.get("fid") and r.get("eid"):
                edges.append((f"fact:{r['fid']}", f"entity:{r['eid']}", 1.0))

        # 2. Fact <-> Chunk (FROM_CHUNK)
        for r in client.run(
            "MATCH (f:Fact {graph: $graph})-[rel]->(c:Chunk {graph: $graph}) "
            "WHERE type(rel) = 'FROM_CHUNK' "
            "RETURN f.fact_id AS fid, c.chunk_id AS cid",
            {"graph": graph},
        ):
            if r.get("fid") and r.get("cid"):
                edges.append((f"fact:{r['fid']}", f"chunk:{r['cid']}", 1.2))

        # 3. Entity <-> Chunk (APPEARS_IN)
        for r in client.run(
            "MATCH (e:Entity {graph: $graph})-[rel]->(c:Chunk {graph: $graph}) "
            "WHERE type(rel) = 'APPEARS_IN' "
            "RETURN coalesce(e.entity_id, e.name) AS eid, c.chunk_id AS cid",
            {"graph": graph},
        ):
            if r.get("eid") and r.get("cid"):
                edges.append((f"entity:{r['eid']}", f"chunk:{r['cid']}", 0.6))

        # 4. Entity <-> Entity (RELATES / IS_A / SYNONYM_OF)
        for r in client.run(
            "MATCH (a:Entity {graph: $graph})-[rel]->(b:Entity {graph: $graph}) "
            "WHERE type(rel) IN ['RELATES', 'IS_A', 'SYNONYM_OF'] "
            "RETURN coalesce(a.entity_id, a.name) AS src, coalesce(b.entity_id, b.name) AS tgt, "
            "type(rel) AS rtype, coalesce(rel.weight, 0.9) AS weight",
            {"graph": graph},
        ):
            if r.get("src") and r.get("tgt"):
                w = float(r.get("weight", 0.9)) if r.get("rtype") == "SYNONYM_OF" else 0.85
                edges.append((f"entity:{r['src']}", f"entity:{r['tgt']}", w))

        # 5. ChildChunk <-> ParentChunk (CHILD_OF)
        for r in client.run(
            "MATCH (ch:Chunk {graph: $graph})-[rel]->(p:Chunk {graph: $graph}) "
            "WHERE type(rel) = 'CHILD_OF' "
            "RETURN ch.chunk_id AS child_id, p.chunk_id AS parent_id",
            {"graph": graph},
        ):
            if r.get("child_id") and r.get("parent_id"):
                edges.append((f"chunk:{r['child_id']}", f"chunk:{r['parent_id']}", 1.0))

        return self.build_from_edges(edges, bidirectional=True)

    def run_ppr(
        self,
        seed_weights: dict[str, float],
        *,
        damping: float = 0.55,
        max_iter: int = 30,
        tol: float = 1e-6,
    ) -> dict[str, float]:
        """运行稀疏幂迭代求解 PPR 稳态得分。"""
        n = len(self._idx_to_node)
        if n == 0 or not seed_weights:
            return {}

        v = np.zeros(n, dtype=np.float64)
        for node_id, weight in seed_weights.items():
            idx = self._node_to_idx.get(node_id)
            if idx is not None and weight > 0:
                v[idx] += float(weight)

        total_seed = v.sum()
        if total_seed <= 0:
            return {}
        v /= total_seed

        if self._transition is None:
            return {
                self._idx_to_node[i]: float(v[i])
                for i in range(n)
                if v[i] > 0
            }

        p = v.copy()
        alpha = max(0.05, min(float(damping), 0.95))
        for _ in range(max_iter):
            # 悬空节点概率回流到重启分布 v，保持总概率守恒为 1
            moved = alpha * (self._transition @ p)
            dangling_mass = max(0.0, 1.0 - float(moved.sum()))
            next_p = moved + dangling_mass * v
            if np.abs(next_p - p).sum() <= tol:
                p = next_p
                break
            p = next_p

        return {
            self._idx_to_node[i]: float(p[i])
            for i in range(n)
            if p[i] > 0.0
        }
