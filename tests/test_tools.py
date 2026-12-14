"""工具测试：计算器安全（ast 白名单，不用 eval）、schema 格式。"""

import pytest

from app.agent.tools import calculator, get_tools_schema, run_tool


def test_calculator_basic():
    assert "20" in calculator("(12+8)")
    assert "4" in calculator("2**2")


def test_calculator_rejects_code_injection():
    result = calculator("__import__('os').system('echo hacked')")
    assert "失败" in result  # 危险表达式必须被拒绝


def test_calculator_div_zero():
    assert "失败" in calculator("1/0")


def test_tools_schema_format():
    schema = get_tools_schema()
    names = {item["function"]["name"] for item in schema}
    assert {"calculator", "get_weather", "get_order_status", "query_knowledge_base"} <= names
    assert all(item["type"] == "function" for item in schema)
    assert all("required" in item["function"]["parameters"] for item in schema)


def test_run_tool_unknown():
    assert "未知工具" in run_tool("not_exist", {})


def test_weather_and_order():
    assert "杭州" in run_tool("get_weather", {"city": "杭州"})
    assert "SO20260001" in run_tool("get_order_status", {"order_id": "SO20260001"})