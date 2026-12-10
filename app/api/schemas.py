"""
api/schemas.py —— FastAPI 请求/响应模型

用 Pydantic 定义接口的数据结构，自动做参数校验和生成 /docs 文档。

question 限 2000 字：防止恶意超长请求把 token 烧光，这是最基本的接口防护。
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="用户问题")
    use_agent: bool = Field(default=False, description="是否启用 Agent 工具调用")
    stream: bool = Field(default=False, description="是否流式返回（流式请用 /chat/stream）")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    refused: bool = False
    tool_trace: list[str] = Field(default_factory=list)


class IngestRequest(BaseModel):
    reset: bool = Field(default=False, description="是否先清空向量库再入库")
