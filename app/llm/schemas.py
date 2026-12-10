
"""
llm/schemas.py —— 跨模块共用的数据结构
用 dataclass 定义 RAG 和 Agent 的返回值，让上层拿到的是"有字段的对象"，
而不是需要记 key 名的裸字典。类型清晰，IDE 能补全。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SearchHit:
    """一条检索结果。"""

    text: str          # 命中的文本块内容
    source: str        # 来源文件名
    score: float       # 相似度得分（越大越相关）
    meta: dict = field(default_factory=dict)  # 附加元数据（页码、章节等）
    final_score: float = 0.0  # 重排后的综合分（轻量重排会覆盖）


@dataclass
class RagAnswer:
    """RAG 问答结果。"""

    answer: str                      # 模型最终回答
    sources: list[str] = field(default_factory=list)  # 引用来源（去重后）
    hits: list[SearchHit] = field(default_factory=list)  # 实际使用的片段
    refused: bool = False            # 是否因资料不足而拒答


@dataclass
class AgentResult:
    """Agent 执行结果。"""

    answer: str                      # 最终自然语言回答
    steps: list[dict] = field(default_factory=list)  # 每轮的原始终态，便于调试讲解
    tool_trace: list[str] = field(default_factory=list)  # 调用过哪些工具
