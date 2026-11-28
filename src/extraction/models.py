"""实体、关系与多元原子事实（HyperFact）的 Pydantic 数据模型"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class Entity(BaseModel):
    """知识图谱实体（支持 EDC 上下文定义与规范类型）"""

    name: str = Field(..., description="实体名称")
    type: str = Field(..., description="实体类型")
    description: str = Field(default="", description="实体描述")
    aliases: list[str] = Field(default_factory=list, description="别名列表")
    chunk_id: str = Field(default="", description="来源文档块 ID")
    entity_id: str = Field(default="", description="稳定实体 ID")
    canonical_type: str = Field(default="", description="EDC 后置对齐后的规范类型")
    context_definition: str = Field(default="", description="EDC 上下文语义定义")


class Relation(BaseModel):
    """实体间二元关系（支持条件/数值修饰 qualifiers）"""

    source: str = Field(..., description="源实体名称")
    target: str = Field(..., description="目标实体名称")
    relation_type: str = Field(..., description="关系类型")
    evidence: str = Field(default="", description="关系在原文中的证据")
    chunk_id: str = Field(default="", description="来源文档块 ID")
    qualifiers: dict[str, str] = Field(default_factory=dict, description="关系限定条件/数值参数")


class Fact(BaseModel):
    """多元原子事实超边（HyperFact）—— 无损保留多实体及工程定量条件"""

    fact_id: str = Field(default="", description="稳定事实 ID")
    statement: str = Field(..., description="完整原子事实陈述")
    entities: list[str] = Field(default_factory=list, description="关联实体名称列表")
    qualifiers: dict[str, str] = Field(default_factory=dict, description="工况/阈值/前提条件")
    evidence: str = Field(default="", description="原文依据片段")
    chunk_id: str = Field(default="", description="来源文档块 ID")
    confidence: float = Field(default=1.0, description="抽取置信度")


class ExtractionResult(BaseModel):
    """单次 LLM 抽取的结果"""

    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    chunk_id: str = Field(default="")
    chunk_text: str = Field(default="", description="原始文本留档")
    section_summary: str = Field(default="", description="可选章节摘要")


class ChunkMetadata(BaseModel):
    """文档分块元数据（支持 Contextual Header 与 Parent-Child 层级分块）"""

    chunk_id: str
    text: str
    token_count: int = 0
    source_doc: str = ""
    page_range: tuple[int, int] = Field(default=(0, 0))
    has_pic_marker: bool = False
    level: Literal["parent", "child"] = Field(default="parent")
    parent_chunk_id: str = Field(default="")
    section_path: str = Field(default="")
    contextual_text: str = Field(default="")
    char_start: int = Field(default=0)
    char_end: int = Field(default=0)
    contains_table: bool = Field(default=False)
