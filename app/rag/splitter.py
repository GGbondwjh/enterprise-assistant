"""
rag/splitter.py —— 文档切块
把长文档切成小块（chunk），每块 500 字左右、相邻块重叠 80 字。

"""

from __future__ import annotations

import re

from app.rag.loader import Document

# 中文句号、问号、叹号、分号，以及英文对应符号
_SENTENCE_END = re.compile(r"(?<=[。！？；!?;])")


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    """
    把一段文本切成多块。

    策略：
    1. 先按空行分段，保留文档结构；
    2. 段内按句子切，尽量不在句子中间断开；
    3. 累积句子到接近 chunk_size 就产出一块；
    4. 下一块从上一块尾部 chunk_overlap 字符处开始，形成重叠。
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    # 按一个或多个空行分段
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            chunks.append(buffer.strip())
        buffer = ""

    for para in paragraphs:
        # 段内按句末标点切，split 会保留标点（因为用了零宽后顾断言）
        sentences = [s for s in _SENTENCE_END.split(para) if s]
        for sentence in sentences:
            # 单句就超过块大小：只能硬切，仍保留重叠
            if len(sentence) > chunk_size:
                flush()
                start = 0
                while start < len(sentence):
                    chunks.append(sentence[start : start + chunk_size].strip())
                    start += chunk_size - chunk_overlap
                continue

            # 加上这句会超长：先产出当前块，再从尾部取重叠部分作为新块开头
            if len(buffer) + len(sentence) > chunk_size:
                tail = buffer[-chunk_overlap:] if chunk_overlap else ""
                flush()
                buffer = tail

            buffer += sentence

    flush()
    return chunks


def split_documents(
    docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80
) -> list[Document]:
    """
    切分多个文档，返回带来源信息的 Document 块列表。
    每个块继承原文档的 source 和 meta，保证回答时能追溯到文件。
    """
    results: list[Document] = []
    for doc in docs:
        for i, chunk in enumerate(split_text(doc.text, chunk_size, chunk_overlap)):
            meta = dict(doc.meta)
            meta["chunk_index"] = i
            results.append(Document(text=chunk, source=doc.source, meta=meta))
    return results
