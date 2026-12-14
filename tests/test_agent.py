"""Agent 测试：模拟 tool_calls 两轮循环，不接真实 API。"""

from app.agent import react
from app.llm.schemas import AgentResult


def test_agent_tool_calls_loop(monkeypatch):
    """第 1 轮模型要求调用计算器，第 2 轮给出最终答案。"""
    responses = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": '{"expression": "12+8"}'},
                }
            ],
        },
        {"role": "assistant", "content": "计算结果是 20"},
    ]
    call_count = {"n": 0}
    seen_messages = []

    def fake_chat(messages, **kwargs):
        seen_messages.append(list(messages))
        r = responses[call_count["n"]]
        call_count["n"] += 1
        return r

    monkeypatch.setattr(react, "chat", fake_chat)
    result = react.run_agent("12加8等于多少")

    assert isinstance(result, AgentResult)
    assert "20" in result.answer
    assert result.tool_trace == ["calculator"]
    assert len(result.steps) == 2
    # 第 2 轮 messages 里必须包含 assistant(tool_calls) 和 tool 消息，且 id 配对
    second = seen_messages[1]
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_1" for m in second)


def test_agent_max_steps(monkeypatch):
    """模型一直调工具时，必须在 max_steps 后停止，不无限循环。"""
    def fake_chat(messages, **kwargs):
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_x",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
                }
            ],
        }

    monkeypatch.setattr(react, "chat", fake_chat)
    result = react.run_agent("一直算", max_steps=2)
    assert "超过上限" in result.answer
    assert len(result.steps) == 2