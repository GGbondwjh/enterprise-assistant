"""
rag/embeddings.py —— 可插拔 Embedding 层
把"文字 → 向量"这件事抽象成统一接口，提供三种实现。
三种实现：1. tfidf   2. local 3. openai_compat 
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import settings

logger = logging.getLogger(__name__)


class BaseEmbedding(ABC):
    """统一接口：所有实现都必须提供 fit 和 embed。"""

    @abstractmethod
    def fit(self, texts: list[str]) -> None:
        """用词料训练/准备向量化器。无状态实现（如 local）直接 pass。"""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """把一组文本转成一组向量。"""

    @property
    def dim(self) -> int:
        """向量维度，便于排查维度不一致问题。"""
        return 0


class TfidfEmbedding(BaseEmbedding):
    """
    兜底方案：TF-IDF 词频向量。

    fit 时用入库语料训练 vectorizer，并 joblib.dump 到 data/cache/tfidf.pkl。
    embed 时优先从磁盘加载，保证查询与入库用的是同一套词表。
    """

    def __init__(self, cache_path: str = "data/cache/tfidf.pkl", max_features: int = 8000):
        self.cache_path = Path(cache_path)
        self.max_features = max_features
        self.vectorizer: TfidfVectorizer | None = None

    def fit(self, texts: list[str]) -> None:
        """训练并持久化词表。入库脚本会调用它。"""
        if not texts:
            logger.warning("TF-IDF fit 收到空语料，跳过")
            return
        # 中文没有空格分词，用字符 n-gram（单字+二字组）代替分词：
        # "年假怎么计算" 会产出 年/假/年假/假怎/怎么/... 这样的特征，
        # 用户问 "年假" 时就能命中。这是无 jieba 依赖时的常用做法。
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            analyzer="char",
            ngram_range=(1, 2),
        )
        self.vectorizer.fit(texts)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, self.cache_path)
        logger.info("TF-IDF 词表已保存，词数=%s", len(self.vectorizer.vocabulary_))

    def embed(self, texts: list[str]) -> list[list[float]]:
        """查询时只 transform，绝不重新 fit，否则词表会漂移。"""
        if self.vectorizer is None:
            if not self.cache_path.exists():
                raise RuntimeError(
                    "TF-IDF 词表不存在，请先运行 python scripts/ingest.py 建立索引"
                )
            self.vectorizer = joblib.load(self.cache_path)
        matrix = self.vectorizer.transform(texts)
        return matrix.toarray().tolist()

    @property
    def dim(self) -> int:
        if self.vectorizer is None and self.cache_path.exists():
            self.vectorizer = joblib.load(self.cache_path)
        return len(self.vectorizer.vocabulary_) if self.vectorizer else 0


class LocalEmbedding(BaseEmbedding):
    """
    本地语义模型：sentence-transformers + BAAI/bge-small-zh-v1.5。

    注意 HF_ENDPOINT 必须在 import sentence_transformers 之前设置，
    否则启动后才改环境变量，下载仍走 huggingface.co（国内可能超时）。
    """

    def __init__(self, model_name: str, hf_endpoint: str):
        os.environ["HF_ENDPOINT"] = hf_endpoint
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "使用 local 方案需要安装 sentence-transformers：pip install sentence-transformers"
            ) from exc
        logger.info("正在加载本地 Embedding 模型 %s（首次会自动下载）", model_name)
        self.model = SentenceTransformer(model_name)
        self._dim = self.model.get_sentence_embedding_dimension()

    def fit(self, texts: list[str]) -> None:
        """本地模型无需训练，空实现即可满足接口。"""
        return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        # normalize_embeddings=True：向量归一化后，余弦相似度可直接用点积计算
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    @property
    def dim(self) -> int:
        return int(self._dim)


class OpenAICompatEmbedding(BaseEmbedding):
    """OpenAI 兼容的云端 Embedding 端点（硅基流动、通义等）。"""

    def __init__(self, base_url: str, api_key: str, model: str):
        if not base_url or not api_key:
            raise RuntimeError("openai_compat 需要配置 OPENAI_COMPAT_BASE_URL 和 API_KEY")
        self.url = f"{base_url.rstrip('/')}/embeddings"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        self.model = model
        self._dim = 0

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            self.url,
            headers=self.headers,
            json={"model": self.model, "input": texts},
            timeout=60,
        )
        if not response.ok:
            raise RuntimeError(f"Embedding 接口报错 {response.status_code}: {response.text[:200]}")
        data = response.json()["data"]
        vectors = [item["embedding"] for item in data]
        self._dim = len(vectors[0]) if vectors else 0
        return vectors

    @property
    def dim(self) -> int:
        return self._dim


def get_embedder(provider: str | None = None) -> BaseEmbedding:
    """工厂函数：按配置返回对应实现。业务代码只认这一个入口。"""
    provider = provider or settings.embedding_provider
    if provider == "tfidf":
        return TfidfEmbedding()
    if provider == "local":
        return LocalEmbedding(settings.embedding_model, settings.hf_endpoint)
    if provider == "openai_compat":
        return OpenAICompatEmbedding(
            settings.openai_compat_base_url,
            settings.openai_compat_api_key,
            settings.openai_compat_embedding_model,
        )
    raise ValueError(f"未知的 EMBEDDING_PROVIDER: {provider}")

