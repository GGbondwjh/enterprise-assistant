"""
rag/retriever.py —— 检索编排（召回 → 重排 → 阈值过滤）

【干什么】
把 embedder + vectorstore + rerank 串成一条线，对外只暴露 retrieve()。
pipeline 不关心底层是 TF-IDF 还是本地模型、是 Chroma 还是 FAISS。
"""

from __future__ import annotations

import logging

from app.config import settings
from app.llm.schemas import SearchHit

logger = logging.getLogger(__name__)

# 单例：避免每次请求都重新加载 Embedding 模型（本地模型加载很慢）
_store = None


def get_store():
    """懒加载向量库单例。首次调用时才初始化。"""
    global _store
    if _store is None:
        from app.rag.embeddings import get_embedder
        from app.rag.vectorstore import VectorStore

        _store = VectorStore(
            embedder=get_embedder(),
            persist_dir=settings.chroma_persist_dir,
            collection=settings.collection_name,
        )
        logger.info("向量库单例已初始化，当前 %s 条", _store.count())
    return _store


def retrieve(
    question: str, top_k: int | None = None, top_n: int | None = None
) -> list[SearchHit]:
    """
    完整检索链路：
    1. 向量化问题 → 从向量库召回 top_k 个候选
    2. 重排 → 取 top_n 个最相关的
    3. 阈值过滤 → 相似度太低的直接丢弃（宁可拒答，不要胡答）
    """
    store = get_store()
    if store.count() == 0:
        return []

    hits = store.query(question, top_k=top_k or settings.top_k)
    hits = rerank_hits(question, hits, top_n or settings.top_n)
    # 用原始相似度做阈值判断（final_score 量纲随重排方法变化，不适合当阈值）
    filtered = [hit for hit in hits if hit.score >= settings.score_threshold]
    logger.info("检索到 %s 条，阈值过滤后保留 %s 条", len(hits), len(filtered))
    return filtered


def rerank_hits(question: str, hits: list[SearchHit], top_n: int) -> list[SearchHit]:
    """单独封装，方便测试时 monkeypatch 替换重排逻辑。"""
    from app.rag.rerank import rerank

    return rerank(question, hits, top_n)

