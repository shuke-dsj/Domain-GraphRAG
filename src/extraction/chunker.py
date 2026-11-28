"""智能 Contextual 父子分块器 —— 真实 Tokenizer 计数、章节面包屑注入与 Markdown 表格保护"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Iterator

from src.extraction.models import ChunkMetadata

logger = logging.getLogger(__name__)

_DEFAULT_TOKENIZER_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "paraphrase-multilingual-MiniLM-L12-v2"
    / "tokenizer.json"
)
_TOKENIZER_CACHE: dict[str, object | None] = {}


def _load_tokenizer(tokenizer_path: str | Path | None = None):
    target = Path(tokenizer_path) if tokenizer_path else _DEFAULT_TOKENIZER_PATH
    key = str(target.resolve()) if target.exists() else "__none__"
    if key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[key]
    if not target.is_file():
        _TOKENIZER_CACHE[key] = None
        return None
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(target))
        _TOKENIZER_CACHE[key] = tok
        return tok
    except Exception as exc:
        logger.warning("Failed to load local tokenizer %s: %s", target, type(exc).__name__)
        _TOKENIZER_CACHE[key] = None
        return None


def _heuristic_token_count(text: str) -> int:
    if not text:
        return 0
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(text) - chinese_chars
    return max(1, int(chinese_chars + other_chars / 3.5 + 0.5))


class SmartChunker:
    """按语义边界与 Markdown 层级切分文档，支持 Contextual Header 与 Parent-Child 分块。"""

    def __init__(
        self,
        target_tokens: int = 1500,
        min_tokens: int = 512,
        tokenizer_path: str | Path | None = None,
    ):
        self.target_tokens = max(1, int(target_tokens))
        self.min_tokens = max(1, int(min_tokens))
        self.tokenizer_path = tokenizer_path
        self._tokenizer = _load_tokenizer(tokenizer_path)

    # ── token 计数 ──────────────────────────────────────────

    def count_tokens(self, text: str) -> int:
        """使用真实本地 Tokenizer 统计 token 数；无模型文件时退回高精度启发式。"""
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False).ids)
        return _heuristic_token_count(text)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """静态兼容接口：优先调用默认本地 Tokenizer 计数。"""
        if not text:
            return 0
        tok = _load_tokenizer(None)
        if tok is not None:
            return len(tok.encode(text, add_special_tokens=False).ids)
        return _heuristic_token_count(text)

    # ── 段落 / 表格 / 标题解析 ─────────────────────────────────

    @staticmethod
    def _is_aligned_table_lines(lines: list[str]) -> bool:
        """判断连续非空行是否构成空格/制表符对齐的纯文本表格（>=2 行且每行 >=2 列）。"""
        if len(lines) < 2:
            return False
        col_counts = []
        for ln in lines:
            if ln.strip().startswith("#"):
                return False
            cols = [c for c in re.split(r"(?:\t|\s{2,})", ln.strip()) if c]
            if len(cols) < 2:
                return False
            col_counts.append(len(cols))
        return max(col_counts) - min(col_counts) <= 1

    @staticmethod
    def _is_table_block(text: str) -> bool:
        raw = text.strip()
        if not raw:
            return False
        if re.match(r"^<table\b[\s\S]*</table>$", raw, re.IGNORECASE):
            return True
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(lines) >= 2 and all(ln.startswith("|") and ln.endswith("|") for ln in lines[:2]):
            return True
        return SmartChunker._is_aligned_table_lines(lines)

    @staticmethod
    def _split_segments_with_offsets(text: str) -> list[dict]:
        """切分语义段并保留相对于原文 text 的精确 char_start/char_end 与章节路径（支持 Markdown/HTML/对齐纯文本表）。"""
        if not text:
            return []

        # 1. 优先匹配 Markdown 管道表与 HTML <table> 块，保留精确起止偏移
        table_pattern = re.compile(
            r"(?:^|\n)((?:\|[^\n]*\|\r?\n?){2,}|<table\b[\s\S]*?</table>)",
            re.MULTILINE | re.IGNORECASE,
        )
        blocks: list[tuple[int, int, str, bool]] = []
        cursor = 0

        for match in table_pattern.finditer(text):
            tbl_start, tbl_end = match.span(1)
            if tbl_start > cursor:
                blocks.extend(SmartChunker._split_plain_paragraphs(text, cursor, tbl_start))
            raw_tbl = text[tbl_start:tbl_end]
            stripped_tbl = raw_tbl.strip()
            if stripped_tbl:
                lead = raw_tbl.find(stripped_tbl)
                blocks.append((tbl_start + lead, tbl_start + lead + len(stripped_tbl), stripped_tbl, True))
            cursor = tbl_end

        if cursor < len(text):
            blocks.extend(SmartChunker._split_plain_paragraphs(text, cursor, len(text)))

        # 标注空格/制表符对齐纯文本表格块
        normalized_blocks: list[tuple[int, int, str, bool]] = []
        for start, end, seg_text, is_table in blocks:
            if not is_table:
                lines = [ln for ln in seg_text.splitlines() if ln.strip()]
                if SmartChunker._is_aligned_table_lines(lines):
                    is_table = True
            normalized_blocks.append((start, end, seg_text, is_table))
        blocks = normalized_blocks

        heading_stack: list[tuple[int, str]] = []
        heading_re = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
        segments: list[dict] = []

        for start, end, seg_text, is_table in blocks:
            # 更新 Markdown 标题栈（支持段落内首行标题）
            first_line = seg_text.splitlines()[0] if seg_text else ""
            h_match = heading_re.match(first_line)
            if h_match and not is_table:
                lvl = len(h_match.group(1))
                title = h_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= lvl:
                    heading_stack.pop()
                heading_stack.append((lvl, title))

            section_path = " > ".join(item[1] for item in heading_stack)
            segments.append(
                {
                    "text": seg_text,
                    "char_start": start,
                    "char_end": end,
                    "is_table": is_table,
                    "section_path": section_path,
                }
            )
        return segments

    @staticmethod
    def _split_plain_paragraphs(text: str, start: int, end: int) -> list[tuple[int, int, str, bool]]:
        sub = text[start:end]
        out: list[tuple[int, int, str, bool]] = []
        pos = 0
        for sep_match in re.finditer(r"(?:\r?\n){2,}", sub):
            seg = sub[pos:sep_match.start()]
            if seg.strip():
                ltrim = len(seg) - len(seg.lstrip())
                rtrim = len(seg.rstrip())
                out.append((start + pos + ltrim, start + pos + rtrim, seg.strip(), False))
            pos = sep_match.end()
        tail = sub[pos:]
        if tail.strip():
            ltrim = len(tail) - len(tail.lstrip())
            rtrim = len(tail.rstrip())
            out.append((start + pos + ltrim, start + pos + rtrim, tail.strip(), False))
        return out

    def _hard_split_text(self, text: str, max_tokens: int, base_offset: int) -> list[tuple[str, int, int]]:
        """当单个无标点片段仍超限时，按字符二分精确切分，保证绝对不超 max_tokens。"""
        pieces: list[tuple[str, int, int]] = []
        n = len(text)
        idx = 0
        while idx < n:
            if self.count_tokens(text[idx:]) <= max_tokens:
                chunk_str = text[idx:].strip()
                if chunk_str:
                    l_off = text[idx:].find(chunk_str)
                    pieces.append((chunk_str, base_offset + idx + l_off, base_offset + idx + l_off + len(chunk_str)))
                break
            lo, hi = 1, n - idx
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if self.count_tokens(text[idx:idx + mid]) <= max_tokens:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            raw_slice = text[idx:idx + best]
            stripped = raw_slice.strip()
            if stripped:
                l_off = raw_slice.find(stripped)
                pieces.append((stripped, base_offset + idx + l_off, base_offset + idx + l_off + len(stripped)))
            idx += best
        return pieces

    @staticmethod
    def _html_table_to_markdown(html_table: str) -> str:
        """将 HTML <table>...</table> 规范化为保留表头+分隔线的 Markdown 表格。"""
        row_matches = re.findall(r"<tr\b[^>]*>([\s\S]*?)</tr>", html_table, re.IGNORECASE)
        if not row_matches:
            return re.sub(r"<[^>]+>", " ", html_table).strip()
        rows: list[list[str]] = []
        for r_html in row_matches:
            cells = re.findall(r"<(?:th|td)\b[^>]*>([\s\S]*?)</(?:th|td)>", r_html, re.IGNORECASE)
            cleaned = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in cells]
            if any(cleaned):
                rows.append(cleaned)
        if len(rows) < 2:
            return "\n".join(" | ".join(r) for r in rows)
        max_cols = max(len(r) for r in rows)
        hdr = rows[0] + [""] * (max_cols - len(rows[0]))
        md_lines = [
            "| " + " | ".join(hdr) + " |",
            "| " + " | ".join(["---"] * max_cols) + " |",
        ]
        for row in rows[1:]:
            padded = row + [""] * (max_cols - len(row))
            md_lines.append("| " + " | ".join(padded) + " |")
        return "\n".join(md_lines)

    @staticmethod
    def _aligned_table_to_markdown(lines: list[str]) -> list[str]:
        rows = [[c.strip() for c in re.split(r"(?:\t|\s{2,})", ln.strip()) if c.strip()] for ln in lines]
        if len(rows) < 2:
            return lines
        max_cols = max(len(r) for r in rows)
        hdr = rows[0] + [""] * (max_cols - len(rows[0]))
        out = [
            "| " + " | ".join(hdr) + " |",
            "| " + " | ".join(["---"] * max_cols) + " |",
        ]
        for row in rows[1:]:
            padded = row + [""] * (max_cols - len(row))
            out.append("| " + " | ".join(padded) + " |")
        return out

    def _split_oversized_table(self, seg: dict, max_tokens: int) -> list[dict]:
        """超限 Markdown / HTML / 空格对齐表格按行切分，并为每个分片自动续写表头。"""
        raw_text = seg["text"]
        if re.match(r"^<table\b", raw_text.strip(), re.IGNORECASE):
            raw_text = self._html_table_to_markdown(raw_text)
        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        if lines and not (lines[0].strip().startswith("|") and lines[0].strip().endswith("|")) and self._is_aligned_table_lines(lines):
            lines = self._aligned_table_to_markdown(lines)
        if len(lines) <= 2 or self.count_tokens("\n".join(lines)) <= max_tokens:
            return [{**seg, "text": "\n".join(lines) if lines else raw_text}]
        header = lines[:2]
        header_text = "\n".join(header)
        if self.count_tokens(header_text) >= max_tokens:
            # 极端情况：仅表头本身就超限，退回文本硬切
            return [
                {
                    "text": p_txt,
                    "char_start": p_s,
                    "char_end": p_e,
                    "is_table": True,
                    "section_path": seg["section_path"],
                }
                for p_txt, p_s, p_e in self._hard_split_text(seg["text"], max_tokens, seg["char_start"])
            ]

        chunks: list[dict] = []
        cur_rows: list[str] = []
        for row in lines[2:]:
            candidate_rows = cur_rows + [row]
            candidate_text = header_text + "\n" + "\n".join(candidate_rows)
            if self.count_tokens(candidate_text) <= max_tokens:
                cur_rows = candidate_rows
                continue

            if cur_rows:
                chunks.append(
                    {
                        "text": header_text + "\n" + "\n".join(cur_rows),
                        "char_start": seg["char_start"],
                        "char_end": seg["char_end"],
                        "is_table": True,
                        "section_path": seg["section_path"],
                    }
                )
                cur_rows = []

            single_with_header = header_text + "\n" + row
            if self.count_tokens(single_with_header) <= max_tokens:
                cur_rows = [row]
            elif self.count_tokens(row) <= max_tokens:
                chunks.append(
                    {
                        "text": row,
                        "char_start": seg["char_start"],
                        "char_end": seg["char_end"],
                        "is_table": True,
                        "section_path": seg["section_path"],
                    }
                )
            else:
                for p_txt, p_s, p_e in self._hard_split_text(row, max_tokens, seg["char_start"]):
                    chunks.append(
                        {
                            "text": p_txt,
                            "char_start": p_s,
                            "char_end": p_e,
                            "is_table": True,
                            "section_path": seg["section_path"],
                        }
                    )
        if cur_rows:
            chunks.append(
                {
                    "text": header_text + "\n" + "\n".join(cur_rows),
                    "char_start": seg["char_start"],
                    "char_end": seg["char_end"],
                    "is_table": True,
                    "section_path": seg["section_path"],
                }
            )
        return chunks

    def _expand_oversized_segments(self, segments: list[dict], max_tokens: int) -> list[dict]:
        expanded: list[dict] = []
        sentence_re = re.compile(r"[^。！？!?；;\n]+(?:[。！？!?；;\n]+|$)")
        for seg in segments:
            seg_text = seg["text"]
            if self.count_tokens(seg_text) <= max_tokens:
                expanded.append(seg)
                continue
            if seg["is_table"]:
                expanded.extend(self._split_oversized_table(seg, max_tokens))
                continue

            # 按句末标点优先切分，仍超限则字符二分硬切
            raw_pieces: list[tuple[str, int, int]] = []
            for m in sentence_re.finditer(seg_text):
                p_txt = m.group(0)
                if not p_txt.strip():
                    continue
                p_start = seg["char_start"] + m.start()
                if self.count_tokens(p_txt.strip()) <= max_tokens:
                    ltrim = len(p_txt) - len(p_txt.lstrip())
                    stripped = p_txt.strip()
                    raw_pieces.append((stripped, p_start + ltrim, p_start + ltrim + len(stripped)))
                else:
                    raw_pieces.extend(self._hard_split_text(p_txt, max_tokens, p_start))

            cur_txt = ""
            cur_start = None
            cur_end = None
            for p_txt, p_s, p_e in raw_pieces:
                joined = (cur_txt + " " + p_txt).strip() if (cur_txt and cur_txt[-1].isascii() and p_txt[0].isascii()) else (cur_txt + p_txt)
                if cur_txt and self.count_tokens(joined) <= max_tokens:
                    cur_txt = joined
                    cur_end = p_e
                else:
                    if cur_txt:
                        expanded.append(
                            {
                                "text": cur_txt,
                                "char_start": cur_start or seg["char_start"],
                                "char_end": cur_end or seg["char_end"],
                                "is_table": False,
                                "section_path": seg["section_path"],
                            }
                        )
                    cur_txt = p_txt
                    cur_start = p_s
                    cur_end = p_e
            if cur_txt:
                expanded.append(
                    {
                        "text": cur_txt,
                        "char_start": cur_start or seg["char_start"],
                        "char_end": cur_end or seg["char_end"],
                        "is_table": False,
                        "section_path": seg["section_path"],
                    }
                )
        return expanded

    # ── 分块迭代 ─────────────────────────────────────────────

    def chunk_iter(
        self,
        text: str,
        source_doc: str = "",
        start_page: int = 1,
        start_chunk_idx: int = 0,
    ) -> Iterator[ChunkMetadata]:
        """将文本划分为父块流（带章节面包屑、Contextual Header 与精确字符偏移）。"""
        raw_segments = self._split_segments_with_offsets(text)
        segments = self._expand_oversized_segments(raw_segments, self.target_tokens)

        buf = ""
        buf_start = 0
        buf_end = 0
        buf_section = ""
        buf_has_table = False
        page_offset = 0
        chunk_idx = start_chunk_idx

        for seg in segments:
            seg_text = seg["text"]
            candidate = f"{buf}\n\n{seg_text}" if buf else seg_text
            buf_tokens = self.count_tokens(buf)
            cand_tokens = self.count_tokens(candidate)

            if buf and cand_tokens > self.target_tokens and buf_tokens >= self.min_tokens:
                yield self._make_chunk(
                    buf,
                    source_doc,
                    start_page + page_offset,
                    chunk_idx,
                    level="parent",
                    section_path=buf_section,
                    char_start=buf_start,
                    char_end=buf_end,
                    contains_table=buf_has_table,
                )
                chunk_idx += 1
                buf = seg_text
                buf_start = seg["char_start"]
                buf_end = seg["char_end"]
                buf_section = seg["section_path"]
                buf_has_table = seg["is_table"]
            elif buf and cand_tokens > self.target_tokens:
                # 若 buf_tokens < min_tokens 但合并后超 target_tokens，仍需先落盘避免突破上限
                yield self._make_chunk(
                    buf,
                    source_doc,
                    start_page + page_offset,
                    chunk_idx,
                    level="parent",
                    section_path=buf_section,
                    char_start=buf_start,
                    char_end=buf_end,
                    contains_table=buf_has_table,
                )
                chunk_idx += 1
                buf = seg_text
                buf_start = seg["char_start"]
                buf_end = seg["char_end"]
                buf_section = seg["section_path"]
                buf_has_table = seg["is_table"]
            else:
                if not buf:
                    buf_start = seg["char_start"]
                    buf_section = seg["section_path"]
                elif seg["section_path"] and not buf_section:
                    buf_section = seg["section_path"]
                buf = candidate
                buf_end = seg["char_end"]
                buf_has_table = buf_has_table or seg["is_table"]

            if "\f" in seg_text:
                page_offset += 1

        if buf.strip():
            yield self._make_chunk(
                buf,
                source_doc,
                start_page + page_offset,
                chunk_idx,
                level="parent",
                section_path=buf_section,
                char_start=buf_start,
                char_end=buf_end,
                contains_table=buf_has_table,
            )

    def chunk(self, text: str, source_doc: str = "", start_page: int = 1) -> list[ChunkMetadata]:
        return list(self.chunk_iter(text, source_doc, start_page))

    def chunk_hierarchical(
        self,
        text: str,
        source_doc: str = "",
        start_page: int = 1,
        *,
        child_target_tokens: int = 300,
        child_overlap_tokens: int = 50,
    ) -> tuple[list[ChunkMetadata], list[ChunkMetadata]]:
        """生成父子双层分块：(parent_chunks, child_chunks)。

        父块保留完整段落与表格，用于注入 LLM 生成上下文与事实抽取；
        子块粒度更细且带上下文重叠，用于高精度稠密向量与 BM25 召回。
        """
        parents = self.chunk(text, source_doc=source_doc, start_page=start_page)
        child_limit = max(1, min(int(child_target_tokens), self.target_tokens))
        overlap_limit = max(0, min(int(child_overlap_tokens), child_limit // 2))
        children: list[ChunkMetadata] = []

        for parent in parents:
            prefix_only = self._build_contextual_text("", source_doc, parent.section_path or "")
            prefix_tokens = self.count_tokens(prefix_only)
            effective_budget = max(32, child_limit - prefix_tokens)
            effective_overlap = max(0, min(overlap_limit, effective_budget // 2))

            sub_segs = self._split_segments_with_offsets(parent.text)
            for s in sub_segs:
                s["char_start"] += parent.char_start
                s["char_end"] += parent.char_start
                s["section_path"] = parent.section_path or s["section_path"]
            expanded = self._expand_oversized_segments(sub_segs, effective_budget)

            cur_items: list[dict] = []
            for seg in expanded:
                joined = "\n\n".join(x["text"] for x in cur_items + [seg])
                if cur_items and self.count_tokens(joined) > effective_budget:
                    c_text = "\n\n".join(x["text"] for x in cur_items)
                    children.append(
                        self._make_chunk(
                            c_text,
                            source_doc,
                            parent.page_range[0],
                            len(children),
                            level="child",
                            parent_chunk_id=parent.chunk_id,
                            section_path=parent.section_path,
                            char_start=cur_items[0]["char_start"],
                            char_end=cur_items[-1]["char_end"],
                            contains_table=any(x["is_table"] for x in cur_items),
                        )
                    )
                    # 保留尾部不超过 effective_overlap tokens 的段落作为重叠上下文
                    overlap_items: list[dict] = []
                    if effective_overlap > 0:
                        for prev in reversed(cur_items):
                            cand = [prev] + overlap_items
                            if self.count_tokens("\n\n".join(x["text"] for x in cand)) <= effective_overlap:
                                overlap_items = cand
                            else:
                                break
                    # 确保加上当前 seg 后不会超 effective_budget（从而保证 contextual_text <= child_limit）
                    while overlap_items and self.count_tokens(
                        "\n\n".join(x["text"] for x in overlap_items + [seg])
                    ) > effective_budget:
                        overlap_items.pop(0)
                    cur_items = overlap_items + [seg]
                else:
                    cur_items.append(seg)

            if cur_items:
                c_text = "\n\n".join(x["text"] for x in cur_items)
                children.append(
                    self._make_chunk(
                        c_text,
                        source_doc,
                        parent.page_range[0],
                        len(children),
                        level="child",
                        parent_chunk_id=parent.chunk_id,
                        section_path=parent.section_path,
                        char_start=cur_items[0]["char_start"],
                        char_end=cur_items[-1]["char_end"],
                        contains_table=any(x["is_table"] for x in cur_items),
                    )
                )

        return parents, children

    @staticmethod
    def _build_contextual_text(text: str, source_doc: str, section_path: str) -> str:
        headers: list[str] = []
        if source_doc:
            headers.append(f"文档: {source_doc}")
        if section_path:
            headers.append(f"章节: {section_path}")
        if not headers:
            return text
        return f"[{' | '.join(headers)}]\n{text}"

    def _make_chunk(
        self,
        text: str,
        source_doc: str,
        page: int,
        idx: int,
        *,
        level: str = "parent",
        parent_chunk_id: str = "",
        section_path: str = "",
        char_start: int = 0,
        char_end: int = 0,
        contains_table: bool = False,
    ) -> ChunkMetadata:
        chunk_id = hashlib.sha256(f"{source_doc}\0{level}\0{char_start}:{char_end}\0{text}".encode("utf-8")).hexdigest()[:16]
        return ChunkMetadata(
            chunk_id=chunk_id,
            text=text,
            token_count=self.count_tokens(text),
            source_doc=source_doc,
            page_range=(page, page),
            has_pic_marker=bool(re.search(r"[<\[【]PIC[>\]】]", text)),
            level=level,
            parent_chunk_id=parent_chunk_id,
            section_path=section_path,
            contextual_text=self._build_contextual_text(text, source_doc, section_path),
            char_start=char_start,
            char_end=char_end,
            contains_table=contains_table or self._is_table_block(text),
        )

    # ── 断点续传支持 ─────────────────────────────────────────

    def save_checkpoint(self, chunks: list[ChunkMetadata], path: str | Path):
        """保存分块结果，支持断点续传"""
        data = [c.model_dump() for c in chunks]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_checkpoint(self, path: str | Path) -> list[ChunkMetadata]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [ChunkMetadata(**item) for item in data]
