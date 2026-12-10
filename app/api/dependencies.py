"""
api/dependencies.py —— 依赖注入

集中创建 RAG / Agent 组件，避免在每个路由里重复初始化。

@lru_cache 让函数只在第一次调用时执行，后续都返回同一个实例。
本地 Embedding 模型加载很慢（几秒），每次请求都加载会拖垮服务。
"""

from functools import lru_cache

from app.rag.retriever import get_store


@lru_cache(maxsize=1)
def get_vector_store():
    """全应用共享一个向量库实例。"""
    return get_store()
