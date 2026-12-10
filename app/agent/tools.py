"""
agent/tools.py —— 工具定义与注册表
定义 Agent 能调用的工具，以及给大模型看的 JSON Schema。
计算器用 ast 解析白名单运算，绝不用 eval —— eval 会执行任意代码，是严重安全漏洞。
"""

from __future__ import annotations

import ast
import logging
import operator
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass
class ToolSpec:
    """一个工具的完整描述：给模型看的 schema + 真正执行的函数。"""

    name: str
    description: str
    parameters: dict  # JSON Schema
    func: Callable[..., str]


# ---------- 工具 1：安全计算器 ----------
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_ast(node: ast.AST) -> float:
    """只递归计算白名单节点，遇到函数调用/变量/属性一律拒绝。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("只支持数字和 + - * / ** % 运算")


def calculator(expression: str) -> str:
    """计算数学表达式。"""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_ast(tree.body)
        return f"{expression} = {result:g}"
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return f"计算失败: {exc}"


# ---------- 工具 2：天气模拟 ----------
def get_weather(city: str) -> str:
    """模拟天气查询。避免引入第三个 API Key，演示足够。"""
    mock_db = {
        "杭州": "多云 18~25℃",
        "北京": "晴 12~22℃",
        "上海": "小雨 16~21℃",
        "深圳": "晴 26~33℃",
    }
    return f"{city}今日天气：{mock_db.get(city, '暂无数据')}（模拟数据）"


# ---------- 工具 3：订单查询模拟 ----------
def get_order_status(order_id: str) -> str:
    """模拟内部订单库。真实项目里这里换成 SQL 查询。"""
    mock_orders = {
        "SO20260001": "已发货，预计 12 月 10 日送达",
        "SO20260002": "待付款",
        "SO20260003": "已完成",
    }
    return f"订单 {order_id}：{mock_orders.get(order_id, '未找到该订单')}"


# ---------- 工具 4：知识库检索 ----------
def query_knowledge_base(question: str) -> str:
    """内部调用 RAG 检索，实现 RAG 与 Agent 两个模块协作。"""
    from app.rag.retriever import retrieve

    hits = retrieve(question)
    if not hits:
        return "知识库中未找到相关资料"
    return "\n".join(f"[{i}] {h.source}: {h.text}" for i, h in enumerate(hits, start=1))


# ---------- 注册表 ----------
TOOLS: dict[str, ToolSpec] = {
    "calculator": ToolSpec(
        name="calculator",
        description="计算数学表达式，支持加减乘除、幂运算、取模。用户问算术题时必须使用。",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "合法的数学表达式，如 (12+8)*2"}
            },
            "required": ["expression"],
        },
        func=calculator,
    ),
    "get_weather": ToolSpec(
        name="get_weather",
        description="查询指定城市今天的天气。用户问天气时使用。",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名，如 杭州"}
            },
            "required": ["city"],
        },
        func=get_weather,
    ),
    "get_order_status": ToolSpec(
        name="get_order_status",
        description="查询销售订单的状态。用户提到订单号时使用。",
        parameters={
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "订单编号，如 SO20260001"}
            },
            "required": ["order_id"],
        },
        func=get_order_status,
    ),
    "query_knowledge_base": ToolSpec(
        name="query_knowledge_base",
        description="检索企业内部知识库，回答规章制度、政策、FAQ 类问题时必须使用。",
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "要检索的问题"}
            },
            "required": ["question"],
        },
        func=query_knowledge_base,
    ),
}


def get_tools_schema() -> list[dict]:
    """转成 DeepSeek / OpenAI 要求的 tools 格式。"""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in TOOLS.values()
    ]


def run_tool(name: str, arguments: dict) -> str:
    """按名字执行工具。未知工具和参数错误都返回字符串，不让 Agent 崩掉。"""
    spec = TOOLS.get(name)
    if spec is None:
        return f"未知工具: {name}"
    try:
        return spec.func(**arguments)
    except TypeError as exc:
        return f"工具 {name} 参数错误: {exc}"
    except Exception as exc:  # 兜底：工具异常不能让整个 Agent 挂掉
        logger.exception("工具 %s 执行异常", name)
        return f"工具 {name} 执行失败: {exc}"
