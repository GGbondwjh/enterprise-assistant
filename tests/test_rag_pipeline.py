"""RAG 主链路测试：命中与拒答两条路径。"""

from app.llm.schemas import SearchHit
from app.rag import pipeline


def test_answer_with_hits(monkeypatch):
    hits = [
        SearchHit(text="年假五天", source="员工手册.txt", score=0.9),
        SearchHit(text="报销标准", source="FAQ.md", score=0.8),
    ]
    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **k: hits)
    monkeypatch.setattr(
        pipeline, "chat", lambda messages, **kwargs: {"content": "根据资料 [1] 年假五天"}
    )

    result = pipeline.answer_with_rag("年假几天")
    assert result.refused is False
    assert "年假" in result.answer
    assert result.sources == ["员工手册.txt", "FAQ.md"]


def test_refuse_when_no_hits(monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve", lambda *a, **k: [])
    called = {"n": 0}

    def fake_chat(*a, **k):
        called["n"] += 1
        return {"content": "不该被调用"}

    monkeypatch.setattr(pipeline, "chat", fake_chat)
    result = pipeline.answer_with_rag("量子力学的定义")
    assert result.refused is True
    assert "无法回答" in result.answer
    assert called["n"] == 0  # 拒答不应调用大模型，省钱


def test_build_context_has_numbering():
    hits = [SearchHit(text="内容A", source="a.txt", score=0.9)]
    context = pipeline.build_context(hits)
    assert "[1]" in context and "a.txt" in context