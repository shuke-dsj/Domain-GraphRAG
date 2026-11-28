"""HippoRAG 2 非破坏性同义边引擎 —— 规则词典 + 词法 + 定义向量三路对齐、一词多义告警与可逆回滚"""

from __future__ import annotations

import logging
import unicodedata

import numpy as np

from src.resolution.llm_disambiguator import LLMDisambiguator
from src.storage.graph_builder import make_entity_id
from src.storage.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


def _norm_term(text: str) -> str:
    return unicodedata.normalize("NFKC", (text or "")).strip().lower()


def _char_bigrams(text: str) -> set[str]:
    norm = "".join(ch for ch in _norm_term(text) if not ch.isspace())
    if len(norm) <= 1:
        return {norm} if norm else set()
    return {norm[i:i + 2] for i in range(len(norm) - 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class SynonymEdgeEngine:
    """以非破坏性加权边 [:SYNONYM_OF] 打通跨文档同义表达，保留原节点与上下文以免疫误合并。"""

    def __init__(
        self,
        *,
        abbreviations: dict[str, str | list[str]] | None = None,
        embedding_model=None,
        llm_disambiguator: LLMDisambiguator | None = None,
        auto_vector_threshold: float = 0.88,
        review_vector_threshold: float = 0.72,
        polysemy_threshold: float = 0.45,
        lexical_threshold: float = 0.55,
    ):
        self.embedding_model = embedding_model
        self.llm_disambiguator = llm_disambiguator
        self.auto_vector_threshold = float(auto_vector_threshold)
        self.review_vector_threshold = float(review_vector_threshold)
        self.polysemy_threshold = float(polysemy_threshold)
        self.lexical_threshold = float(lexical_threshold)

        # 构建双向归一化缩写/别名词典分组
        self._synonym_groups: dict[str, str] = {}
        self._load_abbreviations(abbreviations or {})

    def _load_abbreviations(self, abbreviations: dict[str, str | list[str]]):
        for idx, (abbr, targets) in enumerate(abbreviations.items()):
            group_id = f"grp_{idx}"
            members = [abbr] + (list(targets) if isinstance(targets, (list, tuple)) else [targets])
            existing_gid = None
            for m in members:
                nm = _norm_term(m)
                if nm in self._synonym_groups:
                    existing_gid = self._synonym_groups[nm]
                    break
            gid = existing_gid or group_id
            for m in members:
                nm = _norm_term(m)
                if nm:
                    self._synonym_groups[nm] = gid

    @staticmethod
    def _entity_id_of(entity: dict) -> str:
        if entity.get("entity_id"):
            return str(entity["entity_id"])
        return make_entity_id(str(entity.get("type", "")), str(entity.get("name", "")))

    @staticmethod
    def _entity_type_of(entity: dict) -> str:
        return str(entity.get("canonical_type") or entity.get("type") or "").strip()

    @staticmethod
    def _entity_context_text(entity: dict) -> str:
        defn = entity.get("context_definition") or entity.get("description") or ""
        return f"{entity.get('name', '')} {defn}".strip()

    @staticmethod
    def _is_modifier_subsumption(name_a: str, name_b: str) -> bool:
        """识别常见中文前置定语修饰上下位陷阱（如 `砂岩` vs `细砂岩`），防止词法/高向量盲连。"""
        na, nb = _norm_term(name_a), _norm_term(name_b)
        if not na or not nb or na == nb:
            return False
        shorter, longer = (na, nb) if len(na) < len(nb) else (nb, na)
        # 若短词长度>=2 且作为长词的严格后缀/核心词根（例如 细+砂岩、高速+离心机轴承）
        return len(shorter) >= 2 and longer.endswith(shorter) and len(longer) - len(shorter) >= 1

    def detect_polysemy_conflicts(self, entities: list[dict]) -> list[dict]:
        """检测同名实体在不同文档/块中的语义定义冲突（一词多义预警）。"""
        by_name: dict[str, list[dict]] = {}
        for ent in entities:
            n = _norm_term(ent.get("name", ""))
            defn = str(ent.get("context_definition") or ent.get("description") or "").strip()
            if n and defn:
                by_name.setdefault(n, []).append(ent)

        alerts: list[dict] = []
        if self.embedding_model is None:
            return alerts

        for norm_name, group in by_name.items():
            if len(group) < 2:
                continue
            texts = [str(e.get("context_definition") or e.get("description") or "") for e in group]
            vecs = np.asarray(self.embedding_model.encode(texts, normalize_embeddings=True), dtype=np.float32)
            sims = np.dot(vecs, vecs.T)
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    sim = float(sims[i][j])
                    if sim < self.polysemy_threshold:
                        alerts.append(
                            {
                                "name": group[i].get("name", norm_name),
                                "type_a": self._entity_type_of(group[i]),
                                "type_b": self._entity_type_of(group[j]),
                                "def_a": texts[i],
                                "def_b": texts[j],
                                "similarity": round(sim, 4),
                                "action": "keep_separate_contexts",
                            }
                        )
        return alerts

    def build_links(
        self,
        new_entities: list[dict],
        existing_entities: list[dict] | None = None,
        *,
        evidence_by_eid: dict[str, str] | None = None,
        neighbors_by_eid: dict[str, list[str]] | None = None,
    ) -> dict:
        """为新实体与存量实体执行三路增量同义边匹配与一词多义检测。"""
        all_pool: list[dict] = []
        seen_eids: set[str] = set()
        for ent in list(existing_entities or []) + list(new_entities):
            item = dict(ent)
            eid = self._entity_id_of(item)
            item["entity_id"] = eid
            if eid not in seen_eids and item.get("name"):
                seen_eids.add(eid)
                all_pool.append(item)

        polysemy_alerts = self.detect_polysemy_conflicts(list(existing_entities or []) + list(new_entities))

        # 预计算定义向量
        vecs_by_eid: dict[str, np.ndarray] = {}
        if self.embedding_model is not None and all_pool:
            texts = [self._entity_context_text(e) for e in all_pool]
            vecs = np.asarray(self.embedding_model.encode(texts, normalize_embeddings=True), dtype=np.float32)
            for ent, vec in zip(all_pool, vecs):
                vecs_by_eid[ent["entity_id"]] = vec

        # 按类型分桶（绝对禁止跨类型实体互相建同义边）
        by_type: dict[str, list[dict]] = {}
        for ent in all_pool:
            by_type.setdefault(self._entity_type_of(ent), []).append(ent)

        new_eid_set = {self._entity_id_of(e) for e in new_entities}
        synonym_edges: list[dict] = []
        is_a_edges: list[dict] = []
        review_queue: list[dict] = []
        checked_pairs: set[tuple[str, str]] = set()

        for t_key, bucket in by_type.items():
            bucket.sort(key=lambda e: (str(e.get("name", "")), e["entity_id"]))
            for i in range(len(bucket)):
                ea = bucket[i]
                eid_a = ea["entity_id"]
                na = _norm_term(ea.get("name", ""))
                bg_a = _char_bigrams(ea.get("name", ""))
                for j in range(i + 1, len(bucket)):
                    eb = bucket[j]
                    eid_b = eb["entity_id"]
                    if eid_a not in new_eid_set and eid_b not in new_eid_set:
                        continue
                    pair_key = (min(eid_a, eid_b), max(eid_a, eid_b))
                    if pair_key in checked_pairs:
                        continue
                    checked_pairs.add(pair_key)

                    nb = _norm_term(eb.get("name", ""))
                    if na == nb:
                        continue

                    # 路 1: 领域缩写/别名词典精确匹配（最高置信，0 LLM 成本）
                    grp_a = self._synonym_groups.get(na)
                    grp_b = self._synonym_groups.get(nb)
                    if grp_a and grp_b and grp_a == grp_b:
                        synonym_edges.append(
                            {
                                "source_entity_id": pair_key[0],
                                "target_entity_id": pair_key[1],
                                "source_name": ea["name"],
                                "target_name": eb["name"],
                                "entity_type": t_key,
                                "weight": 0.98,
                                "confidence": 0.98,
                                "method": "dict",
                            }
                        )
                        continue

                    # 路 2 & 路 3: 词法重叠 + 语境向量相似度
                    lex_sim = _jaccard(bg_a, _char_bigrams(eb.get("name", "")))
                    vec_sim = 0.0
                    if eid_a in vecs_by_eid and eid_b in vecs_by_eid:
                        vec_sim = float(np.dot(vecs_by_eid[eid_a], vecs_by_eid[eid_b]))

                    is_subsumption_trap = self._is_modifier_subsumption(ea["name"], eb["name"])

                    # 极高语义相似度且非上下位修饰陷阱 -> 直接建立高权同义边
                    if vec_sim >= self.auto_vector_threshold and not is_subsumption_trap:
                        synonym_edges.append(
                            {
                                "source_entity_id": pair_key[0],
                                "target_entity_id": pair_key[1],
                                "source_name": ea["name"],
                                "target_name": eb["name"],
                                "entity_type": t_key,
                                "weight": round(min(0.97, vec_sim), 4),
                                "confidence": round(min(0.97, vec_sim), 4),
                                "method": "vector",
                            }
                        )
                        continue

                    # 落在灰区（向量灰区、词法相似、或疑似上下位修饰）-> 交 LLM 精判或入待复核队列
                    if (
                        vec_sim >= self.review_vector_threshold
                        or lex_sim >= self.lexical_threshold
                        or (is_subsumption_trap and (vec_sim >= 0.60 or lex_sim >= 0.40))
                    ):
                        if self.llm_disambiguator is not None:
                            ev_map = evidence_by_eid or {}
                            nb_map = neighbors_by_eid or {}
                            verdict = self.llm_disambiguator.decide_pair(
                                ea,
                                eb,
                                evidence_a=ev_map.get(eid_a) or ea.get("evidence", "") or ea.get("description", ""),
                                evidence_b=ev_map.get(eid_b) or eb.get("evidence", "") or eb.get("description", ""),
                                neighbors_a=nb_map.get(eid_a) or [],
                                neighbors_b=nb_map.get(eid_b) or [],
                            )
                            dec = verdict.get("decision", "abstain")
                            conf = float(verdict.get("confidence", 0.0))
                            if dec == "same_entity":
                                synonym_edges.append(
                                    {
                                        "source_entity_id": pair_key[0],
                                        "target_entity_id": pair_key[1],
                                        "source_name": ea["name"],
                                        "target_name": eb["name"],
                                        "entity_type": t_key,
                                        "weight": round(max(0.85, conf), 4),
                                        "confidence": round(conf, 4),
                                        "method": "llm",
                                    }
                                )
                            elif dec == "is_a":
                                canon = _norm_term(str(verdict.get("canonical") or ""))
                                child_id, parent_id = (eid_a, eid_b) if canon == nb else (eid_b, eid_a)
                                is_a_edges.append(
                                    {
                                        "child_entity_id": child_id,
                                        "parent_entity_id": parent_id,
                                        "child_name": ea["name"] if child_id == eid_a else eb["name"],
                                        "parent_name": eb["name"] if parent_id == eid_b else ea["name"],
                                        "confidence": round(conf, 4),
                                        "reason": verdict.get("reason", ""),
                                    }
                                )
                            elif dec == "abstain":
                                review_queue.append(
                                    {
                                        "entity_a": ea["name"],
                                        "entity_b": eb["name"],
                                        "entity_type": t_key,
                                        "vec_sim": round(vec_sim, 4),
                                        "lex_sim": round(lex_sim, 4),
                                        "status": "abstain",
                                        "reason": verdict.get("reason", ""),
                                    }
                                )
                        else:
                            review_queue.append(
                                {
                                    "entity_a": ea["name"],
                                    "entity_b": eb["name"],
                                    "entity_type": t_key,
                                    "vec_sim": round(vec_sim, 4),
                                    "lex_sim": round(lex_sim, 4),
                                    "status": "abstain",
                                    "reason": "命中灰区且未启用 LLM 精判",
                                }
                            )

        return {
            "synonym_edges": synonym_edges,
            "is_a_edges": is_a_edges,
            "review_queue": review_queue,
            "polysemy_alerts": polysemy_alerts,
        }

    def apply_to_neo4j(
        self,
        client: Neo4jClient,
        links: dict,
        *,
        run_id: str = "",
    ) -> dict[str, int]:
        """幂等写入 [:SYNONYM_OF] 与 [:IS_A] 边（完全非破坏性，支持按 run_id 回滚）。"""
        syn_edges = links.get("synonym_edges") or []
        is_a_edges = links.get("is_a_edges") or []
        statements: list[tuple[str, dict]] = []

        if syn_edges:
            syn_cypher = """
            UNWIND $batch AS item
            MATCH (a:Entity {entity_id: item.source_entity_id, graph: $graph})
            MATCH (b:Entity {entity_id: item.target_entity_id, graph: $graph})
            MERGE (a)-[r:SYNONYM_OF]->(b)
            SET r.weight = item.weight,
                r.confidence = item.confidence,
                r.method = item.method,
                r.run_id = $run_id
            """
            statements.append((syn_cypher, {"batch": syn_edges, "graph": client.graph_name, "run_id": run_id}))

        if is_a_edges:
            isa_cypher = """
            UNWIND $batch AS item
            MATCH (c:Entity {entity_id: item.child_entity_id, graph: $graph})
            MATCH (p:Entity {entity_id: item.parent_entity_id, graph: $graph})
            MERGE (c)-[r:IS_A]->(p)
            SET r.confidence = item.confidence,
                r.run_id = $run_id
            """
            statements.append((isa_cypher, {"batch": is_a_edges, "graph": client.graph_name, "run_id": run_id}))

        if statements:
            client.execute_write_batch(statements)
            try:
                from src.retrieval.hybrid_search import bump_graph_version

                bump_graph_version(client.graph_name)
            except Exception:
                pass
        return {"synonym_edges_written": len(syn_edges), "is_a_edges_written": len(is_a_edges)}

    @staticmethod
    def rollback_run(client: Neo4jClient, run_id: str) -> int:
        """按 run_id 精确撤回某批次写入的 [:SYNONYM_OF] / [:IS_A] 边。"""
        if not run_id:
            return 0
        rows = client.run(
            "MATCH (a:Entity {graph: $graph})-[r]->(b:Entity {graph: $graph}) "
            "WHERE type(r) IN ['SYNONYM_OF', 'IS_A'] AND coalesce(r.run_id, '') = $run_id "
            "WITH r, count(r) AS _ "
            "DELETE r RETURN count(*) AS deleted",
            {"graph": client.graph_name, "run_id": run_id},
        )
        deleted = int(rows[0]["deleted"]) if rows else 0
        if deleted > 0:
            try:
                from src.retrieval.hybrid_search import bump_graph_version

                bump_graph_version(client.graph_name)
            except Exception:
                pass
        return deleted
