"""Embedding 测试：工厂返回类型、TF-IDF 持久化一致性。"""

import pytest

from app.rag.embeddings import (
    LocalEmbedding,
    OpenAICompatEmbedding,
    TfidfEmbedding,
    get_embedder,
)


def test_factory_tfidf():
    assert isinstance(get_embedder("tfidf"), TfidfEmbedding)


def test_factory_unknown():
    with pytest.raises(ValueError):
        get_embedder("not-exist")


def test_tfidf_fit_embed_dimension(tmp_path):
    cache = tmp_path / "tfidf.pkl"
    texts = ["年假怎么计算", "报销差旅费用", "请假流程规定"]
    e1 = TfidfEmbedding(cache_path=str(cache))
    e1.fit(texts)
    v1 = e1.embed(["年假"])
    assert len(v1) == 1
    assert len(v1[0]) == e1.dim

    # 模拟服务重启：新实例从磁盘加载词表，维度必须一致
    e2 = TfidfEmbedding(cache_path=str(cache))
    v2 = e2.embed(["年假"])
    assert len(v2[0]) == len(v1[0])


def test_tfidf_embed_without_cache_raises(tmp_path):
    e = TfidfEmbedding(cache_path=str(tmp_path / "none.pkl"))
    with pytest.raises(RuntimeError, match="ingest"):
        e.embed(["问题"])


def test_openai_compat_requires_config():
    with pytest.raises(RuntimeError):
        OpenAICompatEmbedding("", "", "model")