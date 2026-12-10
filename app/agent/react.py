"""
agent/react.py —— Function Calling + ReAct 循环

让大模型自己决定"要不要调工具、调哪个、什么时候停"，多轮循环直到给出答案。

循环流程：
用户问题
  → chat(messages, tools=...) 得到 message
  → 没有 tool_calls → 输出最终答案，结束
  → 有 tool_calls → 执行工具 → 把 tool 结果回填 messages → 再问模型
  → 最多 max_steps 步，防止死循环烧钱
携带 tools 的请求，后续每一轮都必须完整回传 reasoning_content，
否则 API 返回 400。所以 assistant 消息要用完整 message，不能只取 content。
本项目默认用非思考模式（没有 reasoning_content）规避这个负担，
但代码仍按"完整回传"实现，thinking=True 时也能正常工作。
"""

from __future__ import annotations

import logging

from app.agent.executor import execute_tool_calls
from app.agent.tools import get_tools_schema
from app.config import settings
from app.llm.client import chat
from app.llm.prompts import AGENT_SYSTEM_PROMPT
from app.llm.schemas import AgentResult

logger = logging.getLogger(__name__)


def _assistant_message(message: dict) -> dict:
    """
    从 API 返回的 message 里提取需要回传的字段。
    关键：tool_calls 和 reasoning_content 都要带上，不能只留 content。
    """
    result: dict = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        result["tool_calls"] = message["tool_calls"]
    if message.get("reasoning_content"):
        # 思考模式下带 tools 必须回传，否则 400
        result["reasoning_content"] = message["reasoning_content"]
    return result


def run_agent(question: str, *, max_steps: int | None = None, thinking: bool = False) -> AgentResult:
    """
    运行 Agent，返回最终答案和执行轨迹。

    thinking 默认 False（非思考模式），因为：
    1. 延迟低、成本低；
    2. 不需要处理 reasoning_content 回传；
    3. 工具调用任务本身不复杂，非思考模式足够。
    """
    max_steps = max_steps or settings.max_agent_steps
    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[dict] = []
    tool_trace: list[str] = []

    for step in range(1, max_steps + 1):
        logger.info("Agent 第 %s/%s 步", step, max_steps)
        message = chat(messages, tools=get_tools_schema(), thinking=thinking)
        messages.append(_assistant_message(message))

        tool_calls = message.get("tool_calls") or []
        steps.append(
            {
                "step": step,
                "content": message.get("content") or "",
                "tool_calls": [c.get("function", {}).get("name") for c in tool_calls],
            }
        )

        # 模型认为信息够了，给出最终答案
        if not tool_calls:
            answer = message.get("content") or "（模型未返回内容）"
            return AgentResult(answer=answer, steps=steps, tool_trace=tool_trace)

        # 执行工具并回填。顺序不能乱：assistant 之后紧跟 tool 消息。
        for call in tool_calls:
            tool_trace.append(call.get("function", {}).get("name", "unknown"))
        messages.extend(execute_tool_calls(tool_calls))

    # 步数打满仍未收敛：诚实告知，不要假装完成
    logger.warning("Agent 达到最大步数 %s，强制结束", max_steps)
    return AgentResult(
        answer=f"任务步骤超过上限（{max_steps} 步），已停止。请简化问题或检查结果。",
        steps=steps,
        tool_trace=tool_trace,
    )

