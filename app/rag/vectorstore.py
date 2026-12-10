"""
rag/vectorstore.py —— Chroma 向量库封装

把 Chroma 的 add / query / clear / count 包成简单方法，业务代码不用碰 Chroma API。

"""

from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

import chromadb

from app.llm.schemas import SearchHit
from app.rag.embeddings import BaseEmbedding
from app.rag.loader import Document

logger = logging.getLogger(__name__)


class VectorStore:
    """Chroma 的薄封装。"""

    def __init__(self, embedder: BaseEmbedding, persist_dir: str, collection: str):
        self.embedder = embedder
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        # PersistentClient 会把索引写到磁盘，服务重启后数据还在
        self.client = chromadb.PersistentClient(path=persist_dir)
        # metadata 指定距离度量；已有 collection 时 get_or_create 不会重复建
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Document]) -> int:
        """
        入库：先让 embedder.fit（TF-IDF 需要），再向量化，写入 Chroma。
        返回实际写入条数。
        """
        if not chunks:
            logger.warning("没有可入库的文档块")
            return 0

        texts = [c.text for c in chunks]
        # fit 对 local/openai_compat 是空操作；对 TF-IDF 会训练并持久化词表
        self.embedder.fit(texts)
        vectors = self.embedder.embed(texts)

        # Chroma 要求 ids 唯一。用 uuid 而不是序号，避免重复入库时覆盖旧数据。
        ids = [str(uuid4()) for _ in chunks]
        metadatas = [
            {"source": c.source, "chunk_index": c.meta.get("chunk_index", 0)}
            for c in chunks
        ]
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )
        logger.info("入库完成，新增 %s 块，向量维度=%s", len(chunks), self.embedder.dim)
        return len(chunks)

    def query(self, question: str, top_k: int = 8, where: dict | None = None) -> list[SearchHit]:
        """
        检索：问题向量化 → Chroma 相似搜索 → 转成 SearchHit 列表。
        where 支持 metadata 过滤，如 {"source": "员工手册.txt"}。
        """
        if self.count() == 0:
            return []
        vector = self.embedder.embed([question])[0]
        params = {
            "query_embeddings": [vector],
            "n_results": min(top_k, self.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            params["where"] = where
        result = self.collection.query(**params)

        hits: list[SearchHit] = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                SearchHit(
                    text=text,
                    source=meta.get("source", "未知来源"),
                    score=1.0 - distance,  # cosine distance → 相似度
                    meta=meta,
                )
            )
        return hits

    def count(self) -> int:
        """当前库里的向量条数。"""
        return self.collection.count()

    def clear(self) -> None:
        """清空集合，供 ingest.py --reset 使用（幂等重建）。"""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name, metadata={"hnsw:space": "cosine"}
        )
        logger.info("向量库已清空")
