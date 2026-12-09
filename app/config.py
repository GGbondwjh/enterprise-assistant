"""
config.py —— 全局配置中心
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# 必须在任何模块读取环境变量之前加载 .env。
# override=True：让 .env 覆盖系统同名变量，避免系统里残留的旧 Key 生效。
load_dotenv(override=True)


def _get_env(name: str, default: str) -> str:
    """读取环境变量；空字符串也视为未配置，返回默认值。"""
    value = os.getenv(name, "")
    return value if value else default


def _get_int(name: str, default: int) -> int:
    """读取整数型配置。写错成非数字时回退默认值，不让服务直接崩。"""
    raw = os.getenv(name, "")
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    """读取浮点型配置。"""
    raw = os.getenv(name, "")
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    """读取布尔型配置。只认 true/1/yes（忽略大小写），其余为 False。"""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"true", "1", "yes"}


@dataclass(frozen=True)
class Settings:
    """
    所有配置项集中在这里。frozen=True 表示创建后不可修改，
    避免运行时某处偷偷改配置导致难以排查的 bug。
    """

    # ---------- DeepSeek ----------
    deepseek_api_key: str = _get_env("DEEPSEEK_API_KEY", "")
    deepseek_base_url: str = _get_env("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    deepseek_model: str = _get_env("DEEPSEEK_MODEL", "deepseek-flash")

    # ---------- Embedding ----------
    # Literal 限制只能是这三种值，写错 IDE 会提示
    embedding_provider: Literal["tfidf", "local", "openai_compat"] = _get_env(
        "EMBEDDING_PROVIDER", "tfidf"  # type: ignore[assignment]
    )
    embedding_model: str = _get_env("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    hf_endpoint: str = _get_env("HF_ENDPOINT", "https://hf-mirror.com")
    openai_compat_base_url: str = _get_env("OPENAI_COMPAT_BASE_URL", "")
    openai_compat_api_key: str = _get_env("OPENAI_COMPAT_API_KEY", "")
    openai_compat_embedding_model: str = _get_env(
        "OPENAI_COMPAT_EMBEDDING_MODEL", "BAAI/bge-m3"
    )

    # ---------- 向量库 ----------
    chroma_persist_dir: str = _get_env("CHROMA_PERSIST_DIR", "data/chroma")
    collection_name: str = _get_env("COLLECTION_NAME", "enterprise_kb")

    # ---------- RAG ----------
    chunk_size: int = _get_int("CHUNK_SIZE", 500)
    chunk_overlap: int = _get_int("CHUNK_OVERLAP", 80)
    top_k: int = _get_int("TOP_K", 8)
    top_n: int = _get_int("TOP_N", 3)
    # TF-IDF 方案下相关文档多在 0.1~0.3，无关接近 0，故默认 0.08。
    # 切到 local/bge 语义模型时分数更高，应调大到 0.4~0.6。
    score_threshold: float = _get_float("SCORE_THRESHOLD", 0.08)
    rerank_enabled: bool = _get_bool("RERANK_ENABLED", False)

    # ---------- Agent ----------
    max_agent_steps: int = _get_int("MAX_AGENT_STEPS", 6)

    # ---------- 服务 ----------
    log_level: str = _get_env("LOG_LEVEL", "INFO")
    api_host: str = _get_env("API_HOST", "127.0.0.1")
    api_port: int = _get_int("API_PORT", 8000)

    @property
    def chat_url(self) -> str:
        """拼出 Chat Completions 完整地址。官方 base_url 不带 /v1。"""
        return f"{self.deepseek_base_url.rstrip('/')}/chat/completions"

    def validate(self) -> list[str]:
        """启动自检：返回问题列表，空列表代表配置没问题。"""
        problems: list[str] = []
        if not self.deepseek_api_key:
            problems.append("DEEPSEEK_API_KEY 未配置，请复制 .env.example 为 .env 并填写")
        if self.embedding_provider == "openai_compat" and (
            not self.openai_compat_base_url or not self.openai_compat_api_key
        ):
            problems.append(
                "使用 openai_compat 时必须配置 OPENAI_COMPAT_BASE_URL 和 OPENAI_COMPAT_API_KEY"
            )
        if self.chunk_overlap >= self.chunk_size:
            problems.append("CHUNK_OVERLAP 必须小于 CHUNK_SIZE，否则切块会无限重叠")
        return problems


# 全局单例：其他模块 from app.config import settings
settings = Settings()

# 确保数据目录存在（PersistentDirectory 需要目录已存在）
Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
Path("data/cache").mkdir(parents=True, exist_ok=True)

