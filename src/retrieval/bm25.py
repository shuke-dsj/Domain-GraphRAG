"""中英混合工程文本 BM25 词法检索引擎（零外部重型分词依赖）"""

from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata


_TECH_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-._/][a-z0-9]+)*%?", re.IGNORECASE)
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_mixed_zh_en(text: str) -> list[str]:
    """中英混合与工程编号分词：
    - 保留英文/数字/连字符技术编号与百分数（如 nmr、api-13b、35mpa、12%）
    - 对中文连续片段提取 2-gram + 单字，兼顾专业复合词与单字召回
    """
    if not text:
        return []
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []

    for m in _TECH_TOKEN_RE.finditer(norm):
        tok = m.group(0)
        tokens.append(tok)
        # 若含分隔符则同时保留拆分后的子词，提升局部命中率
        if any(sep in tok for sep in ("-", "_", "/", ".")):
            for part in re.split(r"[-._/]+", tok):
                if part:
                    tokens.append(part)

    for m in _ZH_RUN_RE.finditer(norm):
        seg = m.group(0)
        if len(seg) == 1:
            tokens.append(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.append(seg[i:i + 2])
            for ch in seg:
                tokens.append(ch)
    return tokens


class BM25Index:
    """轻量级内存 Okapi BM25 索引，用于毫秒级中英混合词法检索。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self._docs: list[dict] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._avg_dl: float = 0.0
        self._idf: dict[str, float] = {}
        self._text_key: str = "text"
        self._id_key: str = "id"

    def fit(self, docs: list[dict], *, text_key: str = "text", id_key: str = "id") -> "BM25Index":
        self._text_key = text_key
        self._id_key = id_key
        self._docs = list(docs)
        self._doc_tf = []
        self._doc_len = []
        df: Counter[str] = Counter()

        for doc in self._docs:
            toks = tokenize_mixed_zh_en(str(doc.get(text_key, "") or ""))
            tf = Counter(toks)
            self._doc_tf.append(tf)
            self._doc_len.append(len(toks))
            for term in tf.keys():
                df[term] += 1

        n_docs = len(self._docs)
        self._avg_dl = (sum(self._doc_len) / n_docs) if n_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        if not self._docs or top_k <= 0:
            return []
        q_tokens = tokenize_mixed_zh_en(query)
        if not q_tokens:
            return []

        q_counts = Counter(q_tokens)
        avg_dl = self._avg_dl or 1.0
        scored: list[tuple[float, dict]] = []

        for idx, doc in enumerate(self._docs):
            tf = self._doc_tf[idx]
            dl = self._doc_len[idx] or 1
            score = 0.0
            for term, q_freq in q_counts.items():
                if term not in tf or term not in self._idf:
                    continue
                f = tf[term]
                idf = self._idf[term]
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                score += idf * (f * (self.k1 + 1.0) / denom) * (1.0 + 0.1 * (q_freq - 1))
            if score > 0.0:
                item = dict(doc)
                item["bm25_score"] = round(score, 6)
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]
