"""
rag/rerank.py —— 两阶段检索的重排环节

【本项目的策略】
默认轻量重排：综合分 = 语义相似度×0.6 + 关键词命中×0.3 + 新鲜度×0.1
可选 CrossEncoder：RERANK_ENABLED=true 时用 bge-reranker-base 精排，效果更好但更慢。
"""

from __future__ import annotations

import logging
import re

from app.config import settings
from app.llm.schemas import SearchHit

logger = logging.getLogger(__name__)


def _keyword_hit_rate(question: str, text: str) -> float:
    """计算问题里的关键词有多大比例出现在候选文本中。"""
    tokens = set(re.findall(r"[\u4e00-\u9fa5]{2,}|[a-zA-Z0-9]+", question.lower()))
    if not tokens:
        return 0.0
    hit = sum(1 for token in tokens if token in text.lower())
    return hit / len(tokens)


def _freshness(hit: SearchHit) -> float:
    """有 updated 元数据时用简单规则给分；没有就给中性值 0.5。"""
    updated = hit.meta.get("updated")
    if not updated:
        return 0.5
    try:
        year = int(str(updated)[:4])
        return min(max((year - 2020) / 10, 0.0), 1.0)
    except ValueError:
        return 0.5


def rerank(question: str, hits: list[SearchHit], top_n: int | None = None) -> list[SearchHit]:
    """对候选片段重排，返回前 top_n 个。"""
    top_n = top_n or settings.top_n
    for hit in hits:
        hit.final_score = (
            hit.score * 0.6
            + _keyword_hit_rate(question, hit.text) * 0.3
            + _freshness(hit) * 0.1
        )

    # 可选 CrossEncoder 精排：对轻量重排后的前 8 个再打分
    if settings.rerank_enabled:
        hits = _cross_encoder_rerank(question, hits, top_n=8)

    ranked = sorted(hits, key=lambda h: h.final_score, reverse=True)
    logger.debug(
        "重排结果: %s",
        [(round(h.score, 3), round(h.final_score, 3), h.source) for h in ranked[:top_n]],
    )
    return ranked[:top_n]


def _cross_encoder_rerank(question: str, hits: list[SearchHit], top_n: int) -> list[SearchHit]:
    """CrossEncoder 精排（可选增强，需要 sentence-transformers）。"""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        logger.warning("RERANK_ENABLED=true 但未安装 sentence-transformers，跳过精排")
        return hits

    model = CrossEncoder("BAAI/bge-reranker-base")
    pairs = [[question, hit.text] for hit in hits[:top_n]]
    scores = model.predict(pairs)
    for hit, score in zip(hits[:top_n], scores):
        hit.final_score = float(score)
    return hits[:top_n]

