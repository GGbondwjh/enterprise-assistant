"""向量库测试：入库→查询→清空，用临时目录避免污染真实数据。"""

from app.rag.embeddings import TfidfEmbedding
from app.rag.loader import Document
from app.rag.vectorstore import VectorStore


def test_add_query_count_clear(tmp_path):
    cache = tmp_path / "tfidf.pkl"
    embedder = TfidfEmbedding(cache_path=str(cache))
    store = VectorStore(embedder, persist_dir=str(tmp_path / "chroma"), collection="test_kb")

    assert store.count() == 0
    chunks = [
        Document(text="年假按自然年度计算，满一年五天。", source="手册.txt", meta={"chunk_index": 0}),
        Document(text="差旅住宿费一线城市每晚五百元。", source="手册.txt", meta={"chunk_index": 1}),
    ]
    added = store.add(chunks)
    assert added == 2
    assert store.count() == 2

    hits = store.query("年假怎么计算", top_k=2)
    assert len(hits) == 2
    assert hits[0].source == "手册.txt"
    assert 0 <= hits[0].score <= 1.0

    store.clear()
    assert store.count() == 0