"""
rag/loader.py —— 文档加载
把 data/raw/ 目录下的 txt / md 文件读进来，统一转成 Document 对象。
后续切块、向量化都只认 Document，不关心原始文件格式。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """一份文档（或一个文档片段）。"""

    text: str                  # 正文
    source: str                # 来源文件名，用于回答里标注引用
    meta: dict = field(default_factory=dict)  # 扩展字段：页码、章节、更新时间等


def load_documents(dir_path: str | Path) -> list[Document]:
    """
    读取目录下所有 .txt / .md 文件。

    返回：Document 列表。空目录返回空列表，不报错。
    """
    root = Path(dir_path)
    if not root.exists():
        logger.warning("文档目录不存在: %s", root)
        return []

    documents: list[Document] = []
    # rglob 递归查找子目录；sorted 保证入库顺序稳定，便于复现
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".txt", ".md"}:
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            # 遇到 GBK 编码的老文档，尝试兜底解码
            try:
                text = path.read_text(encoding="gbk").strip()
            except UnicodeDecodeError as exc:
                logger.warning("跳过无法解码的文件 %s: %s", path, exc)
                continue
        if not text:
            continue
        documents.append(
            Document(
                text=text,
                source=path.name,
                meta={"path": str(path), "suffix": path.suffix.lower()},
            )
        )
        logger.info("加载文档 %s，共 %s 字符", path.name, len(text))

    return documents

