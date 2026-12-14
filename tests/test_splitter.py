"""切块测试：重叠、来源继承、边界。"""

from app.rag.loader import Document
from app.rag.splitter import split_documents, split_text


def test_split_text_basic():
    text = "第一句话。第二句话。第三句话。" * 40
    chunks = split_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_split_text_short():
    assert split_text("很短的一段。", chunk_size=500, chunk_overlap=80) == ["很短的一段。"]


def test_overlap_exists():
    text = "甲乙丙丁戊己庚辛壬癸。" * 20
    chunks = split_text(text, chunk_size=80, chunk_overlap=20)
    # 相邻块应该共享尾部/头部内容（至少存在公共子串）
    for a, b in zip(chunks, chunks[1:]):
        assert any(a.endswith(b[:i]) for i in range(1, min(10, len(b)) + 1))


def test_split_documents_keeps_source():
    docs = [Document(text="测试内容。" * 200, source="员工手册.txt", meta={"page": 1})]
    chunks = split_documents(docs, chunk_size=100, chunk_overlap=20)
    assert all(c.source == "员工手册.txt" for c in chunks)
    assert all(c.meta["page"] == 1 for c in chunks)
    assert "chunk_index" in chunks[1].meta


def test_invalid_overlap():
    import pytest

    with pytest.raises(ValueError):
        split_text("一段话。", chunk_size=50, chunk_overlap=50)