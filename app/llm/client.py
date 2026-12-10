
"""
llm/client.py —— 大模型统一调用层
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator

import requests

from app.config import settings

logger = logging.getLogger(__name__)


# ---------- 自定义异常：让错误能分层处理 ----------
class LLMError(Exception):
    """大模型调用失败的基类。"""


class LLMAuthError(LLMError):
    """401：Key 无效或过期。"""


class LLMRateLimitError(LLMError):
    """429：限流或余额不足。"""


class LLMResponseError(LLMError):
    """返回结果结构不符合预期。"""


def _build_payload(
    messages: list[dict],
    *,
    model: str | None,
    max_tokens: int,
    temperature: float | None,
    json_mode: bool,
    tools: list[dict] | None,
    thinking: bool,
    reasoning_effort: str | None,
    stream: bool,
) -> dict:
    """
    组装请求体。单独抽成函数是为了让 chat 和 stream_chat 共用同一套规则，
    不会出现"流式和非流式参数不一致"这种低级 bug。
    """
    payload: dict = {
        "model": model or settings.deepseek_model,
        "messages": messages,
        "stream": stream,
        "max_tokens": max_tokens,
    }

    # 思考模式默认开启且 effort 默认 high，所以必须显式传 thinking 开关。
    # 思考模式下 temperature 不生效（官方说明），因此不传，避免误导。
    payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
    if thinking:
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
    elif temperature is not None:
        payload["temperature"] = temperature

    # JSON mode：约束解码，强制模型输出合法 JSON。
    # 注意 prompt 里仍要写"请输出 JSON"，否则模型可能不知道要输出什么结构。
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    # Tool Calls：把工具描述（JSON Schema）交给模型，让它决定是否调用。
    if tools:
        payload["tools"] = tools

    return payload


def _check_response(response: requests.Response) -> None:
    """把 HTTP 状态码翻译成看得懂的中文错误。"""
    if response.status_code == 401:
        raise LLMAuthError("API Key 无效或已过期，请检查 .env 里的 DEEPSEEK_API_KEY")
    if response.status_code == 429:
        raise LLMRateLimitError("请求太频繁或账户余额不足，请稍后重试")
    # 其余 4xx/5xx（如 400 参数错误）交给 requests 抛出，并保留响应体便于排查
    if not response.ok:
        raise LLMError(f"接口返回 {response.status_code}: {response.text[:300]}")


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    max_tokens: int = 800,
    temperature: float | None = 0.0,
    json_mode: bool = False,
    tools: list[dict] | None = None,
    thinking: bool = False,
    reasoning_effort: str | None = None,
    timeout: int = 60,
) -> dict:
    """
    非流式调用，返回完整的 message 字典。

    参数：
        messages: 对话列表，如 [{"role":"user","content":"你好"}]
        json_mode: 是否强制输出 JSON
        tools: 工具 schema 列表（Function Calling）
        thinking: 是否开启思考模式。注意开启后若带 tools，必须完整回传 reasoning_content
        max_tokens: 最大输出 token 数

    返回：
        {"role":"assistant", "content": "...", "tool_calls": None/[...], "reasoning_content": ...}
        返回完整 message 而不是只返回文本，是为了让 Agent 能直接 append 到 messages 里。
    """
    if not settings.deepseek_api_key:
        raise LLMAuthError("还没有配置 API Key，请把 .env.example 复制为 .env 并填入 Key")

    payload = _build_payload(
        messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        json_mode=json_mode,
        tools=tools,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        stream=False,
    )
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.deepseek_api_key}",
    }

    # 429 限流时指数退避重试 2 次：等 1 秒、2 秒。避免一遇限流就失败。
    for attempt in range(3):
        try:
            response = requests.post(
                settings.chat_url, headers=headers, json=payload, timeout=timeout
            )
            _check_response(response)
            break
        except LLMRateLimitError:
            if attempt == 2:
                raise
            wait = 2**attempt
            logger.warning("触发限流，%s 秒后重试（第 %s 次）", wait, attempt + 1)
            time.sleep(wait)

    try:
        result = response.json()
        message = result["choices"][0]["message"]
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        raise LLMResponseError(f"返回结果解析失败: {response.text[:300]}") from exc

    logger.debug("LLM 调用完成，content 长度=%s", len(message.get("content") or ""))
    return message


def chat_text(question: str, system_prompt: str = "你是一个乐于助人的AI助手。", **kwargs) -> str:
    """便捷封装：只想要文本答案时用这个，内部还是走 chat()。"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    message = chat(messages, **kwargs)
    return message.get("content") or ""


def stream_chat(
    messages: list[dict],
    *,
    model: str | None = None,
    max_tokens: int = 800,
    temperature: float | None = 0.0,
    timeout: int = 60,
) -> Iterator[str]:
    """
    流式调用，逐段 yield 增量文本（不是整句话）。

    SSE 协议要点：
    - 服务端返回一行行 "data: {...}"，以 "data: [DONE]" 结束。
    - 增量文本在 choices[0]["delta"]["content"]，不是 message.content。
    """
    if not settings.deepseek_api_key:
        raise LLMAuthError("还没有配置 API Key，请把 .env.example 复制为 .env 并填入 Key")

    payload = _build_payload(
        messages,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        json_mode=False,
        tools=None,
        thinking=False,
        reasoning_effort=None,
        stream=True,
    )
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.deepseek_api_key}",
    }

    # stream=True：requests 不会等全部内容回来，而是一边收一边给。
    with requests.post(
        settings.chat_url, headers=headers, json=payload, timeout=timeout, stream=True
    ) as response:
        _check_response(response)
        for raw_line in response.iter_lines(decode_unicode=True):
            # SSE 每块之间可能有空行，跳过
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data = raw_line[len("data:") :].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content")
                if content:
                    yield content
            except (KeyError, IndexError, json.JSONDecodeError):
                # 单块解析失败就跳过，不让整条流断掉
                logger.debug("跳过无法解析的流式数据块: %s", data[:100])
                continue

