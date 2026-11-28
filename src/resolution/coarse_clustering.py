"""向量粗聚类 —— 类型分桶隔离、顺序无关完全链接聚类与批量候选召回"""

from __future__ import annotations

import numpy as np

from src.embedding import load_embedding_model


class CoarseClusterer:
    """用向量相似度将同类型疑似同义/近义实体聚为候选簇（严格禁止跨类型混聚）"""

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        device: str = "cpu",
        threshold: float = 0.5,
        *,
        offline_mode: bool = False,
    ):
        self.model = load_embedding_model(model_name, device, offline_mode=offline_mode)
        self.threshold = threshold

    @staticmethod
    def _entity_type(entity: dict) -> str:
        return str(entity.get("canonical_type") or entity.get("type") or "").strip()

    @staticmethod
    def _entity_text(entity: dict) -> str:
        desc = entity.get("context_definition") or entity.get("description") or ""
        return f"{entity.get('name', '')} {desc}".strip()

    def cluster(self, entities: list[dict], *, group_by_type: bool = True) -> list[list[dict]]:
        """将实体按类型分桶后执行确定性顺序无关的完全链接聚类，返回候选簇列表。"""
        if not entities:
            return []
        if len(entities) < 2:
            return [entities]

        embeddings = np.asarray(
            self.model.encode([self._entity_text(e) for e in entities], normalize_embeddings=True),
            dtype=np.float32,
        )
        sim_matrix = np.dot(embeddings, embeddings.T)

        # 按类型分桶，确保跨类型实体绝不会进入同一个候选簇
        buckets: dict[str, list[int]] = {}
        for idx, ent in enumerate(entities):
            t_key = self._entity_type(ent) if group_by_type else ""
            buckets.setdefault(t_key, []).append(idx)

        all_clusters: list[list[dict]] = []
        for t_key in sorted(buckets.keys()):
            # 桶内按 (name, entity_id) 确定性排序，消除输入顺序敏感性
            ordered_indices = sorted(
                buckets[t_key],
                key=lambda idx: (str(entities[idx].get("name", "")), str(entities[idx].get("entity_id", ""))),
            )
            local_clusters: list[list[int]] = []
            for idx in ordered_indices:
                best_cluster = None
                best_min_sim = -1.0
                for cluster in local_clusters:
                    sims = [float(sim_matrix[idx][member]) for member in cluster]
                    min_sim = min(sims)
                    if min_sim > self.threshold and min_sim > best_min_sim:
                        best_min_sim = min_sim
                        best_cluster = cluster
                if best_cluster is not None:
                    best_cluster.append(idx)
                else:
                    local_clusters.append([idx])

            for cluster in local_clusters:
                all_clusters.append([entities[i] for i in cluster])

        return all_clusters

    def find_candidates(
        self,
        new_entity: dict,
        existing_entities: list[dict],
        *,
        same_type_only: bool = True,
        top_k: int = 10,
    ) -> list[dict]:
        """批量编码为新实体检索可能同义的同类型存量候选。"""
        if not existing_entities:
            return []

        new_type = self._entity_type(new_entity)
        pool = [
            e for e in existing_entities
            if not same_type_only or not new_type or not self._entity_type(e) or self._entity_type(e) == new_type
        ]
        if not pool:
            return []

        texts = [self._entity_text(new_entity)] + [self._entity_text(e) for e in pool]
        vecs = np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        new_vec = vecs[0]
        pool_vecs = vecs[1:]
        scores = np.dot(pool_vecs, new_vec)

        candidates = []
        for entity, score in zip(pool, scores):
            f_score = float(score)
            if f_score > self.threshold:
                candidates.append({**entity, "similarity": f_score})

        candidates.sort(key=lambda x: x["similarity"], reverse=True)
        return candidates[:top_k]
