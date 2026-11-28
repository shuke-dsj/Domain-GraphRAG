"""AC 自动机实体边界防御 —— Span 映射、可逆视图渲染与 Unicode 归一化"""

from __future__ import annotations

from typing import Set
import unicodedata

import ahocorasick


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """将文本按字符做 NFKC + 小写归一化，同时保留每个归一化字符对应的原文下标。"""
    norm_chars: list[str] = []
    index_map: list[int] = []
    for orig_idx, ch in enumerate(text):
        norm = unicodedata.normalize("NFKC", ch).lower()
        for nc in norm:
            norm_chars.append(nc)
            index_map.append(orig_idx)
    return "".join(norm_chars), index_map


class BoundaryDefender:
    """用 AC 自动机生成不破坏原文偏移的 Span 映射及可逆渲染视图。"""

    MARKER_LEFT = "【"
    MARKER_RIGHT = "】"

    def __init__(self, terminology: list[str]):
        self._automaton = ahocorasick.Automaton()
        self._active_terms: Set[str] = set()
        self._norm_to_term: dict[str, str] = {}
        self.load_terminology(terminology)

    def load_terminology(self, terms: list[str]):
        """加载领域术语白名单，构建归一化 AC 自动机"""
        self._automaton = ahocorasick.Automaton()
        self._active_terms = set()
        self._norm_to_term = {}
        for term in terms:
            raw = term.strip()
            if not raw:
                continue
            norm = unicodedata.normalize("NFKC", raw).lower()
            if norm and norm not in self._norm_to_term:
                self._active_terms.add(raw)
                self._norm_to_term[norm] = raw
                self._automaton.add_word(norm, (norm, raw))
        if self._norm_to_term:
            self._automaton.make_automaton()

    def find_spans(self, text: str) -> list[dict]:
        """扫描原文并返回不重叠、最长匹配优先的原文 Span 列表（不修改原文）。"""
        if not self._norm_to_term or not text:
            return []

        norm_text, index_map = _normalize_with_map(text)
        candidates: list[tuple[int, int, str, str]] = []

        for norm_end, (norm_term, canonical_term) in self._automaton.iter(norm_text):
            norm_start = norm_end - len(norm_term) + 1
            orig_start = index_map[norm_start]
            orig_end = index_map[norm_end] + 1  # exclusive
            candidates.append((orig_start, orig_end, canonical_term, norm_term))

        if not candidates:
            return []

        # 起始位置升序、原文匹配跨度降序（最长术语优先）
        candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))

        selected: list[dict] = []
        for start, end, canonical_term, _ in candidates:
            if self._already_marked(text, start, end - 1):
                continue
            if any(not (end <= item["start"] or start >= item["end"]) for item in selected):
                continue
            selected.append(
                {
                    "start": start,
                    "end": end,
                    "term": text[start:end],
                    "canonical_term": canonical_term,
                }
            )

        selected.sort(key=lambda item: item["start"])
        return selected

    def render_view(self, text: str) -> tuple[str, list[dict]]:
        """生成带【】标记的渲染视图及对应原文 Span 映射表，不污染输入原文偏移。"""
        spans = self.find_spans(text)
        if not spans:
            return text, []

        parts: list[str] = []
        cursor = 0
        for sp in spans:
            s, e = sp["start"], sp["end"]
            parts.append(text[cursor:s])
            parts.append(f"{self.MARKER_LEFT}{text[s:e]}{self.MARKER_RIGHT}")
            cursor = e
        parts.append(text[cursor:])
        return "".join(parts), spans

    @staticmethod
    def restore_text(marked_text: str, spans: list[dict] | None = None) -> str:
        """将 render_view 产生的标记视图无损还原为原文（0 字符偏移误差）。"""
        if not marked_text:
            return marked_text
        if spans is None:
            return marked_text.replace(BoundaryDefender.MARKER_LEFT, "").replace(BoundaryDefender.MARKER_RIGHT, "")

        # 根据已知 spans 精准剔除本次渲染插入的标记，保留原文中原本存在的方括号
        span_set = {(sp["start"], sp["end"]) for sp in spans}
        out: list[str] = []
        i = 0
        orig_cursor = 0
        n = len(marked_text)
        while i < n:
            if marked_text[i] == BoundaryDefender.MARKER_LEFT:
                # 寻找匹配的右标记
                matched = False
                for s, e in span_set:
                    if s == orig_cursor:
                        length = e - s
                        close_idx = i + 1 + length
                        if close_idx < n and marked_text[close_idx] == BoundaryDefender.MARKER_RIGHT:
                            out.append(marked_text[i + 1:close_idx])
                            i = close_idx + 1
                            orig_cursor = e
                            matched = True
                            break
                if matched:
                    continue
            out.append(marked_text[i])
            i += 1
            orig_cursor += 1
        return "".join(out)

    def mark(self, text: str) -> str:
        """兼容接口：返回带标记的渲染视图文本。"""
        view, _ = self.render_view(text)
        return view

    def _already_marked(self, text: str, start: int, end_inclusive: int) -> bool:
        """检查 start 前是否已有 【 且 end 后是否已有 】"""
        before = text[max(0, start - 1):start]
        after = text[end_inclusive + 1:end_inclusive + 2]
        return before == self.MARKER_LEFT and after == self.MARKER_RIGHT

    @property
    def term_count(self) -> int:
        return len(self._active_terms)
