"""多轮对话管理 —— 边界安全的指代消解、轻量级 LLM Query 改写与 Local/Global 路由"""

from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# 绝不能拆开误替换的非指代复合词
_NON_PRONOUN_COMPOUNDS = (
    "其它",
    "其他",
    "其实",
    "其中",
    "极其",
    "应该",
    "应当",
    "该当",
    "此外",
    "因此",
    "如此",
    "此时",
    "此处",
    "此举",
    "这些",
    "那些",
)

_GLOBAL_INTENT_HINTS = ("总结", "概括", "综述", "有哪些", "多少类", "对比", "区别", "所有", "全部", "整体")


class ConversationManager:
    """维护多轮对话上下文，支持安全的指代消解与轻量级 LLM Query Rewrite。"""

    def __init__(self, max_history: int = 10):
        self.history: List[Dict] = []
        self.max_history = max_history
        self._current_entities: List[str] = []
        self._last_intent: Optional[str] = None

    def add_turn(self, user_query: str, answer: str, entities: List[str] = None):
        """记录一轮对话"""
        turn = {
            "user": user_query,
            "answer": answer,
            "entities": entities or [],
        }
        self.history.append(turn)

        if entities:
            self._current_entities = list(entities)

        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    @staticmethod
    def detect_intent(query: str) -> str:
        """粗粒度意图路由：global（宏观总结/对比）vs local（事实/多跳检索）。"""
        if any(hint in (query or "") for hint in _GLOBAL_INTENT_HINTS):
            return "global"
        return "local"

    def resolve_pronouns(self, query: str) -> str:
        """边界安全的规则指代替换：保护 `其它`/`应该`/`其中` 等复合词不被误拆破坏。"""
        if not query or not self._current_entities:
            return query

        target_entity = self._current_entities[0]
        # 使用占位符临时保护非指代复合词
        protected = query
        placeholders: dict[str, str] = {}
        for idx, word in enumerate(_NON_PRONOUN_COMPOUNDS):
            if word in protected:
                token = f"\x00COMP_{idx}\x00"
                placeholders[token] = word
                protected = protected.replace(word, token)

        pronouns = ["它", "这个", "那个", "上述", "该", "此", "其"]
        replaced = False
        for pronoun in pronouns:
            if pronoun in protected:
                # 对于单字指代“该/此/其”，仅在独立指代位置替换，不跨词误伤
                if pronoun in ("该", "此", "其"):
                    pattern = re.compile(rf"(?<![\u4e00-\u9fff]){re.escape(pronoun)}(?=[的是有在为于这那么\s]|$)")
                    new_text = pattern.sub(target_entity, protected)
                    if new_text != protected:
                        protected = new_text
                        replaced = True
                else:
                    protected = protected.replace(pronoun, target_entity)
                    replaced = True

        for token, word in placeholders.items():
            protected = protected.replace(token, word)

        if not replaced:
            if not self._has_explicit_entity(query) and ("呢" in query or "怎么样" in query):
                return f"{target_entity}{query}"
            return query

        return protected

    def rewrite_query(self, query: str, llm=None) -> dict:
        """优先调用轻量 LLM 结合多轮上下文改写追问，失败或无 LLM 时自动回退到安全规则替换。"""
        intent = self.detect_intent(query)
        self._last_intent = intent
        rule_resolved = self.resolve_pronouns(query)

        if llm is None or not self.history or not hasattr(llm, "chat"):
            return {"rewritten_query": rule_resolved, "intent": intent, "used_llm": False}

        prompt = (
            "你负责多轮检索 Query 改写。根据最近对话上下文，将当前用户问题改写为语义完整、无指代歧义的独立检索问题。\n"
            "仅输出严格 JSON：{\"rewritten_query\": \"...\", \"intent\": \"local|global\"}\n\n"
            f"最近对话：\n{self.recent_context}\n\n"
            f"当前问题：{query}"
        )
        try:
            raw = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=256)
            cleaned = raw.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(cleaned)
            rewritten = str(parsed.get("rewritten_query") or "").strip()
            parsed_intent = parsed.get("intent") if parsed.get("intent") in ("local", "global") else intent
            if rewritten:
                return {"rewritten_query": rewritten, "intent": parsed_intent, "used_llm": True}
        except Exception as exc:
            logger.debug("LLM query rewrite failed, falling back to safe rule: %s", type(exc).__name__)

        return {"rewritten_query": rule_resolved, "intent": intent, "used_llm": False}

    def _has_explicit_entity(self, query: str) -> bool:
        """检查查询中是否有显式的实体提及（非代词）"""
        pronouns = {"它", "这个", "那个", "该", "上述", "此", "其", "呢", "怎么样", "什么", "如何"}
        words = set(query.replace("？", "").replace("?", "").split())
        content_words = [w for w in words if w not in pronouns and len(w) >= 2]
        return len(content_words) > 0

    @property
    def recent_entities(self) -> List[str]:
        return self._current_entities

    @property
    def recent_context(self) -> str:
        """最近几轮对话的摘要，供 LLM 参考"""
        if not self.history:
            return ""
        recent = self.history[-3:]
        lines = []
        for t in recent:
            lines.append(f"用户: {t['user']}\n助手: {t['answer'][:200]}")
        return "\n".join(lines)

    def clear(self):
        self.history.clear()
        self._current_entities = []
        self._last_intent = None
