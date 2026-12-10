"""
rag/pipeline.py —— RAG 问答主链路

检索 + 提示词 + 大模型调用，输出带引用、可拒答的最终答案。
这是整个 RAG 模块的"总指挥"。

防幻觉:阈值过滤 + Prompt 硬约束 + 显示引用

数据流：
问题 → retrieve() → 拼 context → RAG_SYSTEM_PROMPT → chat() → RagAnswer
"""

from __future__ import annotations

import logging

from app.llm.client import chat
from app.llm.prompts import RAG_SYSTEM_PROMPT, REFUSE_ANSWER
from app.llm.schemas import RagAnswer, SearchHit
from app.rag.retriever import retrieve

logger = logging.getLogger(__name__)


def build_context(hits: list[SearchHit]) -> str:
    """把检索片段拼成带编号的参考资料文本。"""
    lines: list[str] = []
    for i, hit in enumerate(hits, start=1):
        # 标注来源，模型就能在回答里引用 [1] 并对应到文件
        lines.append(f"[{i}] 来源：{hit.source}\n{hit.text}")
    return "\n\n".join(lines)


def answer_with_rag(
    question: str, *, top_k: int | None = None, top_n: int | None = None
) -> RagAnswer:
    """
    RAG 问答主入口。

    返回 RagAnswer：
    - 无命中 → refused=True，answer 为固定拒答文案（不调大模型，省钱）
    - 有命中 → answer 为模型回答，sources 去重后的来源列表
    """
    hits = retrieve(question, top_k=top_k, top_n=top_n)
    if not hits:
        logger.info("未检到有效片段，直接拒答")
        return RagAnswer(answer=REFUSE_ANSWER, refused=True)

    context = build_context(hits)
    system_prompt = RAG_SYSTEM_PROMPT.format(context=context)
    message = chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        max_tokens=800,
    )
    answer = message.get("content") or ""
    # 来源去重且保持顺序
    sources = list(dict.fromkeys(hit.source for hit in hits))
    return RagAnswer(answer=answer, sources=sources, hits=hits, refused=False)
