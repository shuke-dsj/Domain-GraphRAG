"""LLM 逻辑消歧 —— 4 分类（same_entity / is_a / distinct / abstain）+ 证据邻域精判"""

from __future__ import annotations

import json
import logging
from typing import Literal

from src.llm.base import BaseLLM

logger = logging.getLogger(__name__)

DisambiguationDecision = Literal["same_entity", "is_a", "distinct", "abstain"]

_LEGACY_MAP = {
    "synonym": "same_entity",
    "same_entity": "same_entity",
    "hypernym": "is_a",
    "is_a": "is_a",
    "isolated": "distinct",
    "distinct": "distinct",
    "abstain": "abstain",
}


class LLMDisambiguator:
    """结合类型、上下文定义、原文证据与图邻域判定实体关系（宁漏勿错，支持 abstain）"""

    def __init__(self, llm: BaseLLM, *, min_confidence: float = 0.85):
        self.llm = llm
        self.min_confidence = float(min_confidence)

    def decide_pair(
        self,
        entity_a: dict,
        entity_b: dict,
        *,
        evidence_a: str = "",
        evidence_b: str = "",
        neighbors_a: list[str] | None = None,
        neighbors_b: list[str] | None = None,
        min_confidence: float | None = None,
    ) -> dict:
        """对单个候选实体对进行高精度消歧判决；信息不足或低置信时返回 abstain。"""
        threshold = self.min_confidence if min_confidence is None else float(min_confidence)
        type_a = str(entity_a.get("canonical_type") or entity_a.get("type") or "").strip()
        type_b = str(entity_b.get("canonical_type") or entity_b.get("type") or "").strip()
        if type_a and type_b and type_a != type_b:
            return {
                "entity_a": entity_a.get("name", ""),
                "entity_b": entity_b.get("name", ""),
                "decision": "distinct",
                "canonical": None,
                "confidence": 1.0,
                "reason": f"跨类型隔离: {type_a} != {type_b}",
            }

        prompt = self._build_pair_prompt(
            entity_a,
            entity_b,
            evidence_a=evidence_a,
            evidence_b=evidence_b,
            neighbors_a=neighbors_a or [],
            neighbors_b=neighbors_b or [],
        )
        try:
            raw = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
                response_format={"type": "json_object"},
            )
            cleaned = raw.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(cleaned)
            raw_dec = str(parsed.get("decision", "abstain")).strip().lower()
            decision = _LEGACY_MAP.get(raw_dec, "abstain")
            confidence = float(parsed.get("confidence", 0.0))
            canonical = parsed.get("canonical")
            reason = str(parsed.get("reason", ""))

            if decision in ("same_entity", "is_a") and confidence < threshold:
                return {
                    "entity_a": entity_a.get("name", ""),
                    "entity_b": entity_b.get("name", ""),
                    "decision": "abstain",
                    "canonical": None,
                    "confidence": confidence,
                    "reason": f"置信度 {confidence:.2f} 低于阈值 {threshold:.2f}，保守保留: {reason}",
                }
            return {
                "entity_a": entity_a.get("name", ""),
                "entity_b": entity_b.get("name", ""),
                "decision": decision,
                "canonical": canonical,
                "confidence": confidence,
                "reason": reason,
            }
        except Exception as exc:
            logger.warning("LLM pair disambiguation failed, abstaining: %s", type(exc).__name__)
            return {
                "entity_a": entity_a.get("name", ""),
                "entity_b": entity_b.get("name", ""),
                "decision": "abstain",
                "canonical": None,
                "confidence": 0.0,
                "reason": "LLM 判别不可用或输出异常，保守 abstain",
            }

    @staticmethod
    def _build_pair_prompt(
        entity_a: dict,
        entity_b: dict,
        *,
        evidence_a: str,
        evidence_b: str,
        neighbors_a: list[str],
        neighbors_b: list[str],
    ) -> str:
        return (
            "你是领域知识图谱实体对齐专家。请判断以下两个同类型实体是否指代同一概念。\n\n"
            f"实体 A: {entity_a.get('name', '')} | 类型: {entity_a.get('type', '')} | "
            f"定义: {entity_a.get('context_definition') or entity_a.get('description', '')}\n"
            f"  A 原文依据: {evidence_a[:200] or '无'}\n"
            f"  A 关联邻域: {', '.join(neighbors_a[:5]) or '无'}\n\n"
            f"实体 B: {entity_b.get('name', '')} | 类型: {entity_b.get('type', '')} | "
            f"定义: {entity_b.get('context_definition') or entity_b.get('description', '')}\n"
            f"  B 原文依据: {evidence_b[:200] or '无'}\n"
            f"  B 关联邻域: {', '.join(neighbors_b[:5]) or '无'}\n\n"
            "判决选项（严格 JSON）：\n"
            "- same_entity: 确定指代完全相同的概念（如同义词/缩写全称），可建同义边\n"
            "- is_a: 一方是另一方的子类（如 细砂岩 is_a 砂岩），不可合并为同义\n"
            "- distinct: 明显不同的两个概念\n"
            "- abstain: 依据不足或存在歧义，暂不合并\n"
            '输出格式：{"decision": "same_entity|is_a|distinct|abstain", "canonical": "标准名或上位名", "confidence": 0.95, "reason": "..."}'
        )

    def decide(
        self,
        candidate_cluster: list[dict],
        frequencies: dict[str, int],
    ) -> list[dict]:
        """兼容簇级批量消歧接口（遇失败或空输出回退为 abstain/isolated）。"""
        if len(candidate_cluster) < 2:
            return [
                {"entity": e["name"], "decision": "distinct", "canonical": None, "confidence": 1.0, "reason": "唯一实体"}
                for e in candidate_cluster
            ]

        prompt = self._build_disambiguation_prompt(candidate_cluster, frequencies)

        try:
            raw = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=4096,
                response_format={"type": "json_object"},
            )
            raw = raw.replace("```json", "").replace("```", "").strip()
            decisions = json.loads(raw)
            out = []
            for item in decisions.get("decisions", []) or []:
                norm_dec = _LEGACY_MAP.get(str(item.get("decision", "abstain")).lower(), "abstain")
                out.append(
                    {
                        "entity": item.get("entity", ""),
                        "decision": norm_dec,
                        "canonical": item.get("canonical"),
                        "confidence": float(item.get("confidence", 0.9)),
                        "reason": item.get("reason", ""),
                    }
                )
            return out
        except Exception as e:
            logger.warning("LLM disambiguation failed, abstaining: %s", e)
            return [
                {
                    "entity": e["name"],
                    "decision": "abstain",
                    "canonical": None,
                    "confidence": 0.0,
                    "reason": "消歧失败，保守保留原实体",
                }
                for e in candidate_cluster
            ]

    def _build_disambiguation_prompt(self, cluster: list[dict], freqs: dict[str, int]) -> str:
        entities_desc = []
        for e in cluster:
            name = e["name"]
            f = freqs.get(name, 0)
            t = e.get("type", "")
            d = e.get("context_definition") or e.get("description", "")
            aliases = e.get("aliases", [])
            entities_desc.append(
                f"  - 名称: {name}\n    类型: {t}\n    定义: {d}\n    频次: {f}\n    已有别名: {aliases}"
            )

        entities_block = "\n".join(entities_desc)
        json_template = """{
  "decisions": [
    {"entity": "实体名", "decision": "same_entity|is_a|distinct|abstain", "canonical": "标准名或上位名", "confidence": 0.9, "reason": "理由"}
  ]
}"""

        return (
            "你是领域知识图谱的实体消歧专家。请判断以下候选实体簇中实体关系（宁漏勿错，把握不足请选 abstain）。\n\n"
            f"## 候选实体簇\n{entities_block}\n\n"
            "## 判决规则\n"
            "1. same_entity: 确定指代同一概念（如缩写与全称、规范别名）\n"
            "2. is_a: 子类与父类上下位关系（不可合并，只能建 IS_A）\n"
            "3. distinct: 不同概念\n"
            "4. abstain: 信息不足或存在多义疑点\n\n"
            f"## 输出格式（严格 JSON）\n{json_template}"
        )
