"""Data models for RAG system. 数据模型"""

from dataclasses import dataclass, field
from typing import Optional, Literal, Any

# 定义 RAG 系统的核心数据结构，类型安全的节点类型枚举
NodeType = Literal[
    "section_header",
    "paragraph",
    "table",
    "figure",
    "caption",
    "formula"
]


# PaperNode，结构化表示 PDF 中的每个元素，保留位置、层级、关联关系
@dataclass
class PaperNode:
    """Represents a semantic node in a parsed paper."""
    
    node_id: str
    paper_id: str
    node_type: NodeType

    text: str
    page_num: int
    order: int

    section_path: list[str] = field(default_factory=list)
    bbox: Optional[tuple[float, float, float, float]] = None

    parent_id: Optional[str] = None
    related_ids: list[str] = field(default_factory=list)

    image_path: Optional[str] = None  # saved figure crop path (figures only)

    metadata: dict[str, Any] = field(default_factory=dict)
