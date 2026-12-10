"""
scripts/ingest.py —— 把 data/raw 下的文档灌入向量库

用法：
    python scripts/ingest.py           # 增量入库
    python scripts/ingest.py --reset   # 清空后重建（幂等）

【为什么要做 --reset】
重复入库会产生重复向量，检索结果里同一段出现多次。
--reset 保证重建后状态确定，是排查"检索结果不对"的第一招。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 脚本在 scripts/ 下，直接运行时 sys.path 不含项目根，手动加进去才能 import app
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.logging_config import setup_logging  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402
from app.rag.loader import load_documents  # noqa: E402
from app.rag.splitter import split_documents  # noqa: E402
from app.rag.vectorstore import VectorStore  # noqa: E402

setup_logging()


def ingest_documents(reset: bool = False) -> int:
    """执行入库，返回写入的块数。API 的 /ingest 也复用这个函数。"""
    store = VectorStore(
        embedder=get_embedder(),
        persist_dir=settings.chroma_persist_dir,
        collection=settings.collection_name,
    )
    if reset:
        store.clear()

    docs = load_documents("data/raw")
    if not docs:
        print("data/raw 下没有找到 .txt 或 .md 文档")
        return 0

    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    print(f"加载 {len(docs)} 个文档，切成 {len(chunks)} 块")
    count = store.add(chunks)
    print(f"入库完成：{count} 块，当前向量库共 {store.count()} 条")
    print("提示：向量库已持久化到", settings.chroma_persist_dir)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="文档入库脚本")
    parser.add_argument("--reset", action="store_true", help="先清空向量库再入库")
    args = parser.parse_args()
    ingest_documents(reset=args.reset)


if __name__ == "__main__":
    main()
