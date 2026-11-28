"""Cross-Encoder 重排序 —— 中文/多语言联合上下文重排、进程缓存与语种/降级保护"""

from __future__ import annotations

from collections import OrderedDict
import logging
from pathlib import Path
import re
import threading
import time
from typing import Dict, List
import warnings

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_RERANKER_CACHE_LOCK = threading.Lock()
_RERANKER_MODEL_CACHE: dict[tuple[str, str, bool], object] = {}


def load_reranker_model(model_name: str, device: str, *, offline_mode: bool = False):
    """线程安全地加载并缓存本地/远程 CrossEncoder 实例，避免探测与并发请求重复冷加载。"""
    from sentence_transformers import CrossEncoder

    model_path = Path(model_name).expanduser()
    is_local = model_path.is_dir()
    resolved = str(model_path.resolve()) if is_local else model_name
    local_only = bool(is_local or offline_mode)
    key = (resolved, device, local_only)

    with _RERANKER_CACHE_LOCK:
        cached = _RERANKER_MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        model_logger = logging.getLogger("sentence_transformers")
        previous_level = model_logger.level
        model_logger.setLevel(logging.WARNING)
        try:
            kwargs = {"local_files_only": True} if local_only else {}
            model = CrossEncoder(resolved, device=device, **kwargs)
            if hasattr(model, "max_seq_length"):
                model.max_seq_length = 256
            elif hasattr(model, "max_length"):
                model.max_length = 256
            if str(device).lower().startswith("cpu"):
                try:
                    import torch

                    auto_model = model[0].auto_model
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model[0].auto_model = torch.ao.quantization.quantize_dynamic(
                            auto_model, {torch.nn.Linear}, dtype=torch.qint8
                        )
                except Exception:
                    pass
        finally:
            model_logger.setLevel(previous_level)
        _RERANKER_MODEL_CACHE[key] = model
        return model


def clear_reranker_model_cache() -> None:
    with _RERANKER_CACHE_LOCK:
        _RERANKER_MODEL_CACHE.clear()


class Reranker:
    """用 Cross-Encoder 模型对图谱路径与支撑原文联合打分重排序"""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str = "cpu",
        max_candidates: int = 100,
        *,
        offline_mode: bool = False,
    ):
        self.model_name = model_name
        self.device = device
        self.max_candidates = max(1, int(max_candidates))
        self.offline_mode = offline_mode
        self._model = None
        self._cache_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._batch_cond = threading.Condition()
        self._batch_pending: dict[tuple[str, str], dict] = {}
        self._batch_running = False
        self._score_cache: OrderedDict[tuple[str, str, str], float] = OrderedDict()
        self._score_cache_max = 2048
        self.last_mode = "uninitialized"
        self.last_error = None
        self.last_degraded = False

    def supports_text(self, text: str) -> bool:
        """拦截纯英文 ms-marco 模型误用于中文查询/事实打分。"""
        lowered = (self.model_name or "").lower()
        if "ms-marco" in lowered and _CJK_RE.search(text or ""):
            return False
        return True

    @property
    def model(self):
        if self._model is None:
            try:
                self._model = load_reranker_model(
                    self.model_name,
                    self.device,
                    offline_mode=self.offline_mode,
                )
            except Exception as e:
                logger.warning("Failed to load CrossEncoder: %s", e)
                self.last_error = str(e)
                self._model = False
        return self._model if self._model is not False else None

    @staticmethod
    def normalize_scores(cross_encoder, raw_scores) -> list[float]:
        """避免对已内置 Sigmoid() 的 sentence_transformers.CrossEncoder 二次压缩，同时兼容原始 logits 替身。"""
        act_name = type(getattr(cross_encoder, "activation_fn", None)).__name__
        vals = [float(s) for s in raw_scores]
        if act_name == "Sigmoid":
            return [max(0.0, min(1.0, v)) for v in vals]
        return [Reranker._sigmoid(v) for v in vals]

    @staticmethod
    def _sigmoid(val: float) -> float:
        x = max(-30.0, min(30.0, float(val)))
        return float(1.0 / (1.0 + np.exp(-x)))

    @staticmethod
    def _extract_query_terms(query: str) -> list[str]:
        """抽取查询中的中文字词 2-gram 与英文/数字词元，用于长文本滑窗定位。"""
        terms: list[str] = []
        seen: set[str] = set()
        for seq in re.findall(r"[\u4e00-\u9fff]{2,}", query or ""):
            for i in range(len(seq) - 1):
                bg = seq[i : i + 2]
                if bg not in seen:
                    seen.add(bg)
                    terms.append(bg)
        for tok in re.findall(r"[A-Za-z0-9_.\-]{2,}", (query or "").lower()):
            if tok not in seen:
                seen.add(tok)
                terms.append(tok)
        return terms

    @staticmethod
    def _pick_evidence_window(evidence_text: str, query: str, window_chars: int = 190) -> str:
        """从长证据块中截取与 query 重合度最高的一段窗口，避免截断丢掉后半段核心依据。"""
        if len(evidence_text) <= window_chars:
            return evidence_text
        terms = Reranker._extract_query_terms(query)
        if not terms:
            return evidence_text[:window_chars]

        lowered = evidence_text.lower()
        step = 60
        scan_width = 160
        best_start = 0
        best_score = -1.0
        max_start = max(1, len(evidence_text) - scan_width + 1)
        for pos in range(0, max_start, step):
            chunk = lowered[pos : pos + scan_width]
            unique_hits = sum(1 for t in terms if t in chunk)
            if unique_hits > best_score:
                best_score = unique_hits
                best_start = pos

        if best_score <= 0:
            return evidence_text[:window_chars]

        # 略微回退至邻近句首边界，保持上下文语义完整
        back_limit = max(0, best_start - 30)
        for idx in range(best_start, back_limit, -1):
            if evidence_text[idx - 1] in "。！？；;\n":
                best_start = idx
                break
        return evidence_text[best_start : best_start + window_chars]

    @staticmethod
    def _build_candidate_text(candidate: Dict, query: str = "") -> str:
        path_text = str(candidate.get("path_text", "") or "")
        evidence_text = str(candidate.get("evidence_text", "") or "")
        if query and evidence_text and len(evidence_text) > 180:
            window = Reranker._pick_evidence_window(evidence_text, query, window_chars=190)
            if path_text:
                prefix = path_text.splitlines()[0][:55]
                if window not in path_text:
                    return f"{prefix}\n{window}"[:260]
                return path_text[:250]
            return window[:250]
        if evidence_text and evidence_text not in path_text:
            joined = f"{path_text}\n{evidence_text[:120]}" if path_text else evidence_text[:140]
            return joined[:150]
        return path_text[:150]

    def predict_pairs(self, cross_encoder, pairs: list[tuple[str, str]]) -> list[float]:
        """双层锁缓存 + 单飞动态微批聚合预测（并发未命中自动合并为单次前向）。"""
        if not pairs:
            return []
        use_cache = self._model is not None and type(cross_encoder).__name__ == "CrossEncoder"
        results: list[float | None] = [None] * len(pairs)
        miss_pairs: list[tuple[str, str]] = []

        if use_cache:
            with self._cache_lock:
                for idx, (q, t) in enumerate(pairs):
                    key = (self.model_name, q, t)
                    hit = self._score_cache.get(key)
                    if hit is not None:
                        self._score_cache.move_to_end(key)
                        results[idx] = hit
                    else:
                        miss_pairs.append((q, t))
            if not miss_pairs:
                return [float(x) for x in results]

            # 动态微批聚合（CrossEncoder 单飞 + 15ms 并发窗口合并）
            tracked: dict[int, dict] = {}
            with self._batch_cond:
                for idx, (q, t) in enumerate(pairs):
                    if results[idx] is not None:
                        continue
                    pair = (q, t)
                    entry = self._batch_pending.get(pair)
                    if entry is None:
                        entry = {"done": False, "score": None, "error": None}
                        self._batch_pending[pair] = entry
                    tracked[idx] = entry

                while any(not e["done"] for e in tracked.values()):
                    if not self._batch_running and self._batch_pending:
                        self._batch_running = True
                        deadline = time.monotonic() + 0.025
                        while len(self._batch_pending) < 24:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            self._batch_cond.wait(timeout=rem)
                        batch_items: list[tuple[tuple[str, str], dict]] = []
                        for pair_key in list(self._batch_pending.keys())[:64]:
                            batch_items.append((pair_key, self._batch_pending.pop(pair_key)))
                        self._batch_cond.release()
                        try:
                            # 按文本总长分桶排序后小批预测，降低同一 batch 内的最长 padding 算力浪费
                            indexed_items = sorted(
                                enumerate(batch_items),
                                key=lambda x: len(x[1][0][0]) + len(x[1][0][1]),
                            )
                            sorted_pairs = [item[0] for _, item in indexed_items]
                            try:
                                sorted_pred = list(
                                    cross_encoder.predict(
                                        sorted_pairs,
                                        batch_size=8,
                                        show_progress_bar=False,
                                    )
                                )
                            except TypeError:
                                sorted_pred = list(cross_encoder.predict(sorted_pairs, show_progress_bar=False))
                            pred = [0.0] * len(batch_items)
                            for (orig_idx, _), val in zip(indexed_items, sorted_pred):
                                pred[orig_idx] = float(val)
                            batch_pairs = [k for k, _ in batch_items]
                            with self._cache_lock:
                                for pair_key, val in zip(batch_pairs, pred):
                                    score = float(val)
                                    cache_key = (self.model_name, pair_key[0], pair_key[1])
                                    self._score_cache[cache_key] = score
                                    if len(self._score_cache) > self._score_cache_max:
                                        self._score_cache.popitem(last=False)
                            with self._batch_cond:
                                for (_, entry), val in zip(batch_items, pred):
                                    entry["score"] = float(val)
                                    entry["done"] = True
                        except Exception as exc:
                            with self._batch_cond:
                                for _, entry in batch_items:
                                    entry["error"] = exc
                                    entry["done"] = True
                        finally:
                            self._batch_cond.acquire()
                            self._batch_running = False
                            self._batch_cond.notify_all()
                    else:
                        self._batch_cond.wait(timeout=0.05)

            for idx, entry in tracked.items():
                if entry.get("error") is not None:
                    raise entry["error"]
                results[idx] = float(entry["score"])
            return [float(x) for x in results]

        with self._predict_lock:
            unique_miss: list[tuple[str, str]] = []
            miss_indices: list[int] = []
            unique_lookup: dict[tuple[str, str], int] = {}
            for idx, pair in enumerate(pairs):
                miss_indices.append(idx)
                if pair not in unique_lookup:
                    unique_lookup[pair] = len(unique_miss)
                    unique_miss.append(pair)
            if unique_miss:
                try:
                    pred = list(
                        cross_encoder.predict(
                            unique_miss,
                            batch_size=min(32, len(unique_miss)),
                            show_progress_bar=False,
                        )
                    )
                except TypeError:
                    pred = list(cross_encoder.predict(unique_miss, show_progress_bar=False))
                pred_map = {pair: float(val) for pair, val in zip(unique_miss, pred)}
                for idx in miss_indices:
                    results[idx] = pred_map[pairs[idx]]
        return [float(x) for x in results]

    def _predict_cached(self, cross_encoder, pairs: list[tuple[str, str]]) -> list[float]:
        return self.predict_pairs(cross_encoder, pairs)

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_n: int = 10,
        min_score: float = 0.0,
    ) -> List[Dict]:
        """对候选路径/证据列表进行 Cross-Encoder 联合打分和排序"""
        if not candidates:
            self.last_mode = "empty"
            self.last_degraded = False
            return []
        candidates = [dict(c) for c in candidates[: self.max_candidates]]

        if not self.supports_text(query + " " + " ".join(str(c.get("path_text", ""))[:80] for c in candidates[:3])):
            self.last_error = f"Reranker model '{self.model_name}' does not support CJK queries safely"
            self.last_mode = "vector_fallback"
            self.last_degraded = True
            logger.warning("English-only CrossEncoder '%s' blocked for CJK input; falling back", self.model_name)
            return self._fallback_rerank(candidates, top_n)

        cross_encoder = self.model
        if cross_encoder is None:
            self.last_mode = "vector_fallback"
            self.last_degraded = True
            logger.info("CrossEncoder not available, using vector_score as fallback")
            return self._fallback_rerank(candidates, top_n)

        if (
            type(cross_encoder).__name__ == "CrossEncoder"
            and str(self.device).lower().startswith("cpu")
        ):
            shortlist = min(len(candidates), max(int(top_n) * 2, 24))
            candidates = candidates[:shortlist]

        texts = [self._build_candidate_text(c, query=query) for c in candidates]
        pairs = [(query, t) for t in texts]

        try:
            raw_scores = self._predict_cached(cross_encoder, pairs)
        except Exception as e:
            self.last_error = str(e)
            self.last_mode = "vector_fallback"
            self.last_degraded = True
            logger.warning("CrossEncoder inference failed: %s", e)
            return self._fallback_rerank(candidates, top_n)

        self.last_mode = "cross_encoder"
        self.last_degraded = False
        self.last_error = None

        for i, raw_score in enumerate(raw_scores):
            val = float(raw_score)
            candidates[i]["rerank_raw_score"] = val
            candidates[i]["rerank_score"] = val

        candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        filtered = [c for c in candidates if min_score is None or c.get("rerank_score", 0) >= min_score]
        return filtered[:top_n]

    def _fallback_rerank(self, candidates: List[Dict], top_n: int) -> List[Dict]:
        """回退：使用向量/PPR 分数排序并标记降级"""
        for c in candidates:
            c["degraded"] = True
            if "rerank_score" not in c:
                c["rerank_score"] = c.get("vector_score", 0)
        candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return candidates[:top_n]

    def rerank_and_format(
        self,
        query: str,
        candidates: List[Dict],
        top_n: int = 10,
        min_score: float = 0.0,
    ) -> str:
        """重排序并输出格式化上下文"""
        ranked = self.rerank(query, candidates, top_n, min_score)
        return self.format_ranked(ranked)

    @staticmethod
    def format_ranked(ranked: List[Dict]) -> str:
        lines = []
        for i, item in enumerate(ranked, 1):
            score = item.get("rerank_score", 0)
            path = item.get("path_text", "")
            descs = " | ".join(d for d in item.get("descriptions", []) if d)
            lines.append(f"[{i}] (score={score:.3f}) {path}")
            if descs:
                lines.append(f"    描述: {descs}")

        return "\n".join(lines)
