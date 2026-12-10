"""
agent/executor.py —— 工具调用执行器
把模型返回的 tool_calls 逐个执行，组装成 API 要求的 tool 消息。
assistant(tool_calls) → tool(id=call_1) → tool(id=call_2) → 下一轮请求
"""

from __future__ import annotations

import json
import logging

from app.agent.tools import run_tool

logger = logging.getLogger(__name__)


def execute_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """
    执行一批工具调用，返回可直接 append 到 messages 的 tool 消息列表。

    tool_calls 形如：
    [{"id": "call_xx", "type": "function",
      "function": {"name": "calculator", "arguments": "{\"expression\":\"1+1\"}"}}]
    注意 arguments 是 JSON 字符串，必须先 json.loads。
    """
    tool_messages: list[dict] = []
    for call in tool_calls:
        function = call.get("function", {})
        name = function.get("name", "")
        raw_args = function.get("arguments", "{}") or "{}"
        try:
            arguments = json.loads(raw_args)
        except json.JSONDecodeError:
            logger.warning("工具 %s 的参数不是合法 JSON: %s", name, raw_args)
            arguments = {}

        logger.info("执行工具 %s，参数=%s", name, arguments)
        result = run_tool(name, arguments)
        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "content": str(result),
            }
        )
    return tool_messages
