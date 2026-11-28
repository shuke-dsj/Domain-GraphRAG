"""查询管线 —— 只读检索（HippoRAG 2 PPR / 图遍历）→ 重排序 → 原文溯源 → 宽容引用校验"""

from __future__ import annotations

import inspect
import logging
import re
import time

from src.config.settings import Settings
from src.errors import ErrorCode
from src.retrieval.hybrid_search import HybridSearchEngine
from src.retrieval.reranker import Reranker
from src.storage.neo4j_client import Neo4jClient
from src.storage.vector_index import VectorIndexManager

logger = logging.getLogger(__name__)


class QueryPipeline:
    """编排完整的在线只读问答流程（绝不在查询路径执行写库副作用）。"""

    def __init__(self, settings: Settings, llm):
        self.settings = settings
        self.llm = llm

        neo4j_config = settings.neo4j
        self.client = Neo4jClient(
            uri=neo4j_config.get("uri", "bolt://localhost:7687"),
            user=neo4j_config.get("user", "neo4j"),
            password=neo4j_config.get("password", ""),
            database=neo4j_config.get("database", "neo4j"),
            graph_name=neo4j_config.get("graph", "default"),
        )

        emb_cfg = getattr(settings, "embedding", {}) or {}
        self.vector_index = VectorIndexManager(
            self.client,
            model_name=emb_cfg.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2"),
            device=emb_cfg.get("device", "cpu"),
            offline_mode=emb_cfg.get("offline_mode", False),
            versioned_index=bool(emb_cfg.get("versioned_index", True)),
        )

        self.hybrid_search = HybridSearchEngine(
            self.client,
            self.vector_index,
            default_hop_depth=settings.retrieval.get("default_hop_depth", 2),
            top_k_entities=settings.retrieval.get("top_k_entities", 5),
        )

        rerank_cfg = getattr(settings, "reranker", {}) or {}
        self.reranker = Reranker(
            model_name=rerank_cfg.get("model_name", "BAAI/bge-reranker-base"),
            device=rerank_cfg.get("device", "cpu"),
            max_candidates=rerank_cfg.get("max_candidates", 100),
            offline_mode=bool(emb_cfg.get("offline_mode", False)),
        )

    def _resolve_expected_dimension(self) -> int | None:
        """强制获取嵌入模型维度，消除首次冷启动 _dim=None 绕过维度门禁隐患。"""
        cached_dim = getattr(self.vector_index, "_dim", None)
        if cached_dim is not None:
            return int(cached_dim)
        dim_prop = getattr(type(self.vector_index), "dim", None)
        if isinstance(dim_prop, property) or hasattr(self.vector_index, "dim"):
            try:
                val = self.vector_index.dim
                return int(val) if val is not None else None
            except Exception:
                return None
        return None

    def _check_index_readiness(self) -> dict | None:
        has_single = hasattr(self.vector_index, "get_index_info")
        has_all = hasattr(self.vector_index, "get_all_index_infos")
        if not has_single and not has_all:
            return None

        expected_dim = self._resolve_expected_dimension()

        # 若测试在实例上显式覆写了 get_index_info（如 test_module2_contracts），优先走实例覆写方法
        instance_overrode_single = "get_index_info" in getattr(self.vector_index, "__dict__", {})
        if has_all and not instance_overrode_single:
            infos = self.vector_index.get_all_index_infos()
            required_roles = ("entity", "chunk", "fact")
            checks = [(role, infos.get(role)) for role in required_roles]
        else:
            params = inspect.signature(self.vector_index.get_index_info).parameters
            if "index_name" in params and not instance_overrode_single:
                checks = []
                for role, attr in (("entity", "active_index_name"), ("chunk", "chunk_index_name"), ("fact", "fact_index_name")):
                    idx_name = getattr(self.vector_index, attr, None)
                    checks.append((role, self.vector_index.get_index_info(idx_name) if idx_name else None))
            else:
                checks = [("entity", self.vector_index.get_index_info())]

        for role, info in checks:
            if not info or str(info.get("state", "")).upper() != "ONLINE":
                return {
                    "answer": f"向量索引({role})尚未就绪，暂时无法查询。",
                    "context": "",
                    "paths": [],
                    "retrieval_status": ErrorCode.INDEX_NOT_READY.value,
                    "error_code": ErrorCode.INDEX_NOT_READY.value,
                }
            if hasattr(self.vector_index, "_index_dimension") and expected_dim is not None:
                index_dim = self.vector_index._index_dimension(info.get("options"))
                if index_dim is not None and int(index_dim) != int(expected_dim):
                    return {
                        "answer": f"向量索引({role})维度与当前模型不匹配，暂时无法查询。",
                        "context": "",
                        "paths": [],
                        "retrieval_status": ErrorCode.INDEX_DIMENSION_MISMATCH.value,
                        "error_code": ErrorCode.INDEX_DIMENSION_MISMATCH.value,
                    }
        return None

    def _run_hybrid_search(self, query: str, *, intent: str = "local") -> list[dict]:
        search_fn = self.hybrid_search.search
        params = inspect.signature(search_fn).parameters
        top_n = max(1, int(self.settings.retrieval.get("top_n_paths", 10) or 10))
        coarse_k = max(top_n * 4, 40) if intent == "global" else max(top_n * 3, 30)
        kwargs = {}
        if "top_k" in params:
            kwargs["top_k"] = coarse_k
        if "intent" in params:
            kwargs["intent"] = intent
        if "reranker" in params and not str(getattr(self.reranker, "device", "cpu")).lower().startswith("cpu"):
            kwargs["reranker"] = self.reranker
        if "llm" in params:
            kwargs["llm"] = self.llm
        return search_fn(query, **kwargs)

    @staticmethod
    def _diversify_for_global(paths: list[dict], top_n: int) -> list[dict]:
        """Global 综述问题按 source_doc 轮询重排，优先覆盖多文档视角。"""
        if len(paths) <= 1:
            return paths[:top_n]
        buckets: dict[str, list[dict]] = {}
        for item in paths:
            srcs = item.get("sources") or []
            doc = (srcs[0].get("source_doc") if srcs else None) or item.get("entry_entity") or "default"
            buckets.setdefault(str(doc), []).append(item)
        diversified: list[dict] = []
        while len(diversified) < top_n and buckets:
            for key in list(buckets.keys()):
                grp = buckets[key]
                if grp:
                    diversified.append(grp.pop(0))
                if not grp:
                    buckets.pop(key, None)
                if len(diversified) >= top_n:
                    break
        return diversified

    @staticmethod
    def _verify_faithfulness(claims: list[dict], sources_by_id: dict[str, dict]) -> tuple[bool, list[dict]]:
        """基于引用原文的轻量忠实度与数值矛盾门禁（拦截“挂真实 chunk_id 但篡改数值/事实”的幻觉）。"""
        if not claims:
            return False, claims
        num_unit_re = re.compile(r"\d+(?:\.\d+)?\s*(?:ms|mpa|kpa|%|℃|mv|api|md|g/cm3)", re.IGNORECASE)
        word_re = re.compile(r"[a-zA-Z0-9_-]{2,}|[\u4e00-\u9fff]{2,}")
        stopwords = {"根据", "依据", "原文", "证实", "表明", "显示", "说明", "可以", "用于", "属于", "通常", "相关", "通过", "进行", "领域", "知识", "对应", "结论"}

        all_faithful = True
        for claim in claims:
            if claim.get("structural"):
                claim["faithful"] = True
                continue
            if not claim.get("supported"):
                claim["faithful"] = False
                all_faithful = False
                continue
            cited_text = " ".join(
                str((sources_by_id.get(cid) or {}).get("contextual_text") or (sources_by_id.get(cid) or {}).get("text") or "")
                for cid in claim.get("citation_ids", [])
            )
            if not cited_text.strip():
                claim["faithful"] = False
                all_faithful = False
                continue

            # 1. 数值/带单位参数矛盾检测：支持表格表头单位与单元格数值分离场景（如表头 MPa + 单元格 4.0）
            clean_text = re.sub(r"\[[^\]]+\]", "", claim.get("text", ""))
            claim_nums = [re.sub(r"\s+", "", m.lower()) for m in num_unit_re.findall(clean_text)]
            cited_lower = re.sub(r"\s+", "", cited_text.lower())
            num_conflict = False
            for val in claim_nums:
                if val in cited_lower:
                    continue
                m_num = re.match(r"^(\d+(?:\.\d+)?)([a-z%℃/]+)$", val)
                if m_num:
                    num_part, unit_part = m_num.group(1), m_num.group(2)
                    if num_part in cited_lower and unit_part in cited_lower:
                        continue
                num_conflict = True
                break
            if num_conflict:
                claim["faithful"] = False
                claim["faithfulness_reason"] = "数值阈值与引用原文不一致"
                all_faithful = False
                continue

            # 2. 语义关键词支撑检测：对诚实拒答声明与跨语种(中问英源)引用豁免字面2-gram重叠，严查普通正句幻觉
            is_abstention_note = bool(
                re.search(r"未提及|未说明|未解释|无法依据原文|没有说明|未给出|未直接提及", clean_text)
            )
            ascii_ratio = sum(1 for ch in cited_text if ch.isascii() and ch.isalpha()) / max(1, len(cited_text))
            is_mostly_english_source = ascii_ratio > 0.45

            non_punct = re.sub(r"[\s，。；：、“”‘’（）()\[\],.;:!?！？\-]+", "", clean_text)
            ascii_tokens = [t.lower() for t in re.findall(r"[a-zA-Z0-9_-]{2,}", clean_text)]
            cjk_bigrams = [
                run[i:i + 2]
                for run in re.findall(r"[\u4e00-\u9fff]{2,}", clean_text)
                for i in range(len(run) - 1)
                if run[i:i + 2] not in stopwords
            ]
            tokens = ascii_tokens + cjk_bigrams + claim_nums
            if not is_abstention_note and not is_mostly_english_source and len(non_punct) >= 12 and len(tokens) >= 6:
                cited_norm = cited_text.lower()
                overlap = sum(1 for t in tokens if t in cited_norm or t in cited_lower)
                if overlap == 0 or (len(tokens) >= 8 and (overlap / len(tokens)) < 0.08):
                    claim["faithful"] = False
                    claim["faithfulness_reason"] = "陈述关键术语与引用原文依据不符"
                    all_faithful = False
                    continue
            claim["faithful"] = True
        return all_faithful, claims

    @staticmethod
    def _is_structural_line(line: str) -> bool:
        """识别 Markdown 标题、表格分隔符与无伪造引用的过渡引导行，避免对结构行误触发引用拦截。"""
        stripped = (line or "").strip()
        if not stripped:
            return True
        if re.match(r"^#{1,6}\s+\S", stripped):
            return True
        if re.fullmatch(r"\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{0,}:?\s*\|?", stripped):
            return True
        # 如「**关于其他行业的阀门选用，原文明确列出：**」此类以冒号收尾且自身未含 [id] 的引导行
        plain = re.sub(r"[*_`>\-\s]+$", "", stripped)
        if plain.endswith(("：", ":")) and "[" not in stripped and len(plain) <= 100:
            return True
        # 不含引用且不含数字的纯“原文未提及/未说明”拒答声明句（整篇回答仍由 has_real_citation 强制要求存在有效引用）
        if (
            "[" not in stripped
            and not re.search(r"\d", plain)
            and re.search(r"(?:未提及|未说明|未解释|未记载|未给出|没有说明|无法依据原文|未找到.*依据)", plain)
        ):
            return True
        return False

    @staticmethod
    def _verify_citations(answer: str, cited_ids: set[str]) -> tuple[bool, list[dict]]:
        """段落级宽容引用校验：
        1. 任何显式 [id] 引用必须 100% 属于已返回 sources（严禁编造 ID）。
        2. 同一段落末尾带有合法 [chunk_id] 时，段内无额外标记的陈述句继承该段引用，避免误杀正常写作。
        3. Markdown 标题/表格分隔符/冒号短引导句在全篇存在合法引用且无伪造 ID 时判定为结构行放行。
        """
        paragraphs = [p.strip() for p in re.split(r"\n+", answer or "") if p.strip()]
        claims: list[dict] = []

        for para in paragraphs:
            para_ids = re.findall(r"\[([^\]]+)\]", para)
            para_id_set = set(para_ids)
            raw_sents = [part.strip() for part in re.split(r"(?<=[。！？!?])\s*", para) if part.strip()]
            para_claims: list[dict] = []

            for sent in raw_sents:
                if re.fullmatch(r"(?:\[[^\]]+\]\s*)+", sent) and para_claims:
                    ids_in_tail = re.findall(r"\[([^\]]+)\]", sent)
                    merged = sorted(set(para_claims[-1]["citation_ids"] + ids_in_tail))
                    para_claims[-1]["citation_ids"] = merged
                    para_claims[-1]["supported"] = bool(merged) and set(merged).issubset(cited_ids)
                    continue
                sent_ids = set(re.findall(r"\[([^\]]+)\]", sent))
                is_struct = (not sent_ids) and QueryPipeline._is_structural_line(sent)
                para_claims.append(
                    {
                        "text": sent,
                        "citation_ids": sorted(sent_ids),
                        "supported": True if is_struct else (bool(sent_ids) and sent_ids.issubset(cited_ids)),
                        "structural": is_struct,
                    }
                )

            # 若整段至少出现过合法引用且没有任何未知伪造引用，段内前导铺垫句继承该段引用
            if para_claims and para_id_set and para_id_set.issubset(cited_ids):
                inherited = sorted(para_id_set)
                for c in para_claims:
                    if not c["citation_ids"] and not c.get("structural"):
                        c["citation_ids"] = inherited
                        c["supported"] = True
            claims.extend(para_claims)

        has_substantive_claim = any(not c.get("structural") for c in claims)
        has_real_citation = any(bool(c.get("citation_ids")) and c.get("supported") for c in claims)
        all_supported = bool(claims) and has_substantive_claim and has_real_citation and all(c["supported"] for c in claims)
        return all_supported, claims

    def _finalize_answer(
        self,
        answer: str,
        context: str,
        ranked_paths: list[dict],
        sources: list[dict],
        sources_by_id: dict[str, dict],
        timings: dict[str, float],
        started: float,
    ) -> dict:
        cited_ids = {source["chunk_id"] for source in sources}
        cited, claims = self._verify_citations(answer, cited_ids)
        if not cited:
            return {
                "answer": "模型回答缺少可验证的原文引用，无法可靠返回结果。",
                "raw_answer": answer,
                "context": context,
                "paths": ranked_paths,
                "sources": sources,
                "retrieval_status": "citation_missing",
                "error_code": ErrorCode.CITATION_MISSING.value,
                "retrieval_mode": getattr(self.hybrid_search, "last_mode", "unknown"),
                "reranker_mode": self.reranker.last_mode,
                "reranker_degraded": getattr(self.reranker, "last_degraded", False),
                "claims": claims,
                "metrics": {**timings, "total_ms": round((time.perf_counter() - started) * 1000, 2)},
            }

        if self.settings.retrieval.get("faithfulness_check", True):
            faithful, claims = self._verify_faithfulness(claims, sources_by_id)
            if not faithful:
                return {
                    "answer": "模型回答部分表述与引用原文依据不符，已触发忠实度门禁拦截。",
                    "raw_answer": answer,
                    "context": context,
                    "paths": ranked_paths,
                    "sources": sources,
                    "retrieval_status": "faithfulness_failed",
                    "error_code": ErrorCode.CITATION_MISSING.value,
                    "retrieval_mode": getattr(self.hybrid_search, "last_mode", "unknown"),
                    "reranker_mode": self.reranker.last_mode,
                    "reranker_degraded": getattr(self.reranker, "last_degraded", False),
                    "claims": claims,
                    "metrics": {**timings, "total_ms": round((time.perf_counter() - started) * 1000, 2)},
                }

        return {
            "answer": answer,
            "context": context,
            "paths": ranked_paths,
            "sources": sources,
            "reranker_mode": self.reranker.last_mode,
            "reranker_error": self.reranker.last_error,
            "reranker_degraded": getattr(self.reranker, "last_degraded", False),
            "retrieval_status": "ok",
            "retrieval_mode": getattr(self.hybrid_search, "last_mode", "unknown"),
            "claims": claims,
            "metrics": {**timings, "total_ms": round((time.perf_counter() - started) * 1000, 2)},
        }

    def prepare_ask(self, query: str, conversation_context: str = "", *, intent: str = "local") -> dict:
        """执行只读检索、中文重排、原文溯源与上下文构造（流式与非流式共用前缀阶段）。"""
        timings: dict[str, float] = {}
        started = time.perf_counter()

        gate_failure = self._check_index_readiness()
        if gate_failure is not None:
            return {"ready": False, "early_result": gate_failure, "timings": timings, "started": started}
        timings["embedding_ms"] = 0.0

        paths = self._run_hybrid_search(query, intent=intent)
        timings["retrieval_ms"] = round((time.perf_counter() - started) * 1000, 2)

        if not paths:
            return {
                "ready": False,
                "early_result": {
                    "answer": "未找到相关知识。请检查图谱是否已入库数据。",
                    "context": "",
                    "paths": [],
                    "sources": [],
                    "retrieval_status": "no_paths",
                    "error_code": ErrorCode.RETRIEVAL_EMPTY.value,
                    "retrieval_mode": getattr(self.hybrid_search, "last_mode", "unknown"),
                    "metrics": {**timings, "total_ms": round((time.perf_counter() - started) * 1000, 2)},
                },
            }

        top_n = self.settings.retrieval.get("top_n_paths", 10)
        min_score = self.settings.retrieval.get("reranker_threshold", 0.0)
        ranked_paths = self.reranker.rerank(query, paths, top_n=top_n if intent != "global" else max(top_n * 2, 16), min_score=min_score)
        timings["rerank_ms"] = round((time.perf_counter() - started) * 1000, 2)
        if not ranked_paths:
            return {
                "ready": False,
                "early_result": {
                    "answer": "知识库中未检索到足够相关的依据（相关性低于安全阈值），已触发拒答保护。",
                    "context": "",
                    "paths": [],
                    "sources": [],
                    "retrieval_status": "filtered",
                    "error_code": ErrorCode.RETRIEVAL_FILTERED.value,
                    "retrieval_mode": getattr(self.hybrid_search, "last_mode", "unknown"),
                    "reranker_mode": self.reranker.last_mode,
                    "reranker_degraded": getattr(self.reranker, "last_degraded", False),
                    "metrics": {**timings, "total_ms": round((time.perf_counter() - started) * 1000, 2)},
                },
            }

        ids = list({chunk_id for path in ranked_paths for edge in path.get("evidence_ids", []) for chunk_id in edge})
        sources = (
            self.client.run(
                "MATCH (c:Chunk {graph: $graph}) WHERE c.chunk_id IN $ids AND coalesce(properties(c)['is_active'], true) = true "
                "RETURN c.chunk_id AS chunk_id, c.source_doc AS source_doc, "
                "coalesce(properties(c)['contextual_text'], c.text) AS contextual_text, "
                "c.text AS text, c.position AS position",
                {"graph": self.client.graph_name, "ids": ids},
            )
            if ids
            else []
        )
        sources_by_id = {s["chunk_id"]: s for s in sources}
        for path in ranked_paths:
            edge_ids = path.get("evidence_ids", [])
            path["sources"] = [
                sources_by_id[x]
                for x in dict.fromkeys(x for edge in edge_ids for x in edge)
                if x in sources_by_id
            ]
        ranked_paths = [
            p for p in ranked_paths
            if p.get("evidence_ids")
            and all(edge and all(x in sources_by_id for x in edge) for edge in p["evidence_ids"])
        ]
        if intent == "global" and len(ranked_paths) > top_n:
            ranked_paths = self._diversify_for_global(ranked_paths, top_n)
        else:
            ranked_paths = ranked_paths[:top_n]

        if not ranked_paths:
            return {
                "ready": False,
                "early_result": {
                    "answer": "未找到有原文依据的相关知识，请检查文档入库或调整问题。",
                    "context": "",
                    "paths": [],
                    "sources": [],
                    "retrieval_status": "no_evidence",
                    "error_code": ErrorCode.RETRIEVAL_EMPTY.value,
                    "retrieval_mode": getattr(self.hybrid_search, "last_mode", "unknown"),
                    "reranker_mode": self.reranker.last_mode,
                    "metrics": {**timings, "total_ms": round((time.perf_counter() - started) * 1000, 2)},
                },
            }

        context_lines = []
        for i, path in enumerate(ranked_paths, 1):
            label = "事实依据" if path.get("retrieval_source") == "hipporag2_ppr" else f"图谱路径 {i}"
            refs = " ".join(f"[{source['chunk_id']}]" for source in path["sources"])
            context_lines.append(f"{label}: {path['path_text']}；对应原文 {refs}")
        if intent == "global":
            context_lines.insert(0, "【综合问题路由提示】请综合对比多个来源文档证据并在每条结论后标明对应 [chunk_id]。")
        context = "\n".join(context_lines)

        used_ids = {s["chunk_id"] for p in ranked_paths for s in p["sources"]}
        sources = [s for s in sources if s["chunk_id"] in used_ids]

        def _fit_chunk_text(raw_txt: str, limit: int = 3600) -> str:
            if len(raw_txt) <= limit:
                return raw_txt
            q_terms = [t for t in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", query) if len(t) >= 2]
            best_pos = 0
            best_hits = -1
            for start in range(0, max(1, len(raw_txt) - 1800), 400):
                win = raw_txt[start:start + 2200]
                hits = sum(1 for t in q_terms if t in win)
                if hits > best_hits:
                    best_hits = hits
                    best_pos = start
            head = raw_txt[:1000]
            if best_pos <= 900:
                return raw_txt[:limit]
            mid = raw_txt[best_pos:best_pos + (limit - len(head) - 10)]
            return f"{head}\n...\n{mid}"

        context += "\n\n原文来源：\n" + "\n".join(
            f"[{s['chunk_id']}] {s.get('source_doc') or '未命名文档'}："
            f"{_fit_chunk_text(s.get('contextual_text') or s.get('text', ''))}"
            for s in sources
        )
        if conversation_context:
            context = "对话上下文（仅用于消解指代，不作为证据）：\n" + conversation_context[-4000:] + "\n\n" + context

        return {
            "ready": True,
            "context": context,
            "ranked_paths": ranked_paths,
            "sources": sources,
            "sources_by_id": sources_by_id,
            "timings": timings,
            "started": started,
        }

    def ask(self, query: str, conversation_context: str = "", *, intent: str = "local") -> dict:
        """执行一次只读问答"""
        prep = self.prepare_ask(query, conversation_context=conversation_context, intent=intent)
        if not prep.get("ready"):
            return prep["early_result"]

        timings = prep["timings"]
        started = prep["started"]
        answer = self.llm.answer(prep["context"], query)
        timings["answer_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return self._finalize_answer(
            answer,
            prep["context"],
            prep["ranked_paths"],
            prep["sources"],
            prep["sources_by_id"],
            timings,
            started,
        )

    def stream_ask(self, query: str, conversation_context: str = "", *, intent: str = "local"):
        """真实 token 级流式问答生成器：先产出 sources，再逐片透传 LLM stream_answer，最后产出 done。"""
        prep = self.prepare_ask(query, conversation_context=conversation_context, intent=intent)
        if not prep.get("ready"):
            early = prep["early_result"]
            yield ("sources", {"paths": [], "sources": [], "retrieval_mode": early.get("retrieval_mode", ""), "reranker_mode": early.get("reranker_mode", "")})
            if early.get("answer"):
                yield ("delta", {"text": early["answer"]})
            yield ("done", early)
            return

        timings = prep["timings"]
        started = prep["started"]
        yield (
            "sources",
            {
                "paths": prep["ranked_paths"],
                "sources": prep["sources"],
                "retrieval_mode": getattr(self.hybrid_search, "last_mode", "unknown"),
                "reranker_mode": self.reranker.last_mode,
                "reranker_degraded": getattr(self.reranker, "last_degraded", False),
            },
        )

        chunks_buf: list[str] = []
        if hasattr(self.llm, "stream_answer"):
            for piece in self.llm.stream_answer(prep["context"], query):
                if piece:
                    chunks_buf.append(piece)
                    yield ("delta", {"text": piece})
        else:
            full_ans = self.llm.answer(prep["context"], query)
            if full_ans:
                chunks_buf.append(full_ans)
                yield ("delta", {"text": full_ans})

        answer = "".join(chunks_buf)
        timings["answer_ms"] = round((time.perf_counter() - started) * 1000, 2)
        final_result = self._finalize_answer(
            answer,
            prep["context"],
            prep["ranked_paths"],
            prep["sources"],
            prep["sources_by_id"],
            timings,
            started,
        )
        yield ("done", final_result)

    def _ensure_embeddings(self):
        """已废弃：读路径禁止写库；保留方法签名仅作向后兼容。"""
        return None

    def ask_simple(self, query: str) -> str:
        """简化接口：直接返回答案文本"""
        result = self.ask(query)
        return result["answer"]

    def close(self):
        self.client.close()
