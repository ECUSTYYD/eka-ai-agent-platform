"""Embedding：优先本地 BGE-small-zh，模型不可用时降级零依赖哈希向量。

所有向量统一 L2 归一化，归一化后余弦相似度等价于点积。
哈希向量只保证字面/二元词重合，不具备 BGE 的语义泛化能力，界面会明确标识。
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

_model = None
_embedder = None


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def get_model():
    """获取 BGE 模型单例；不可用时抛异常，由 build_embedder 决定是否降级。"""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(str(settings.embedding_path_abs))
    return _model


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class BGEEmbedder:
    name = f"bge-small-zh:{settings.embedding_dim}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        # BGE 官方查询侧指令前缀，文档侧不加
        query = f"为这个句子生成表示以用于检索相关文章：{text}"
        return self.embed_documents([query])[0]


class HashEmbedder:
    """字符 unigram+bigram 哈希到 512 维，确定性、无需下载。"""

    name = "hash-ngram:512"
    dim = 512

    @staticmethod
    def _tokens(text: str) -> list[str]:
        text = (text or "").lower()
        words = re.findall(r"[a-z0-9]+", text)
        chars = re.findall(r"[\u4e00-\u9fff]", text)
        return words + chars + ["".join(pair) for pair in zip(chars, chars[1:])]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in self._tokens(text):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                matrix[row, index] += sign * (1.0 + min(len(token), 2) * 0.25)
        return _normalize(matrix).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def build_embedder() -> Embedder:
    global _embedder
    if _embedder is not None:
        return _embedder

    if not settings.embedding_path_abs.exists():
        logger.warning("BGE 模型目录不存在，使用 hash-ngram 演示向量: %s", settings.embedding_path_abs)
        _embedder = HashEmbedder()
        return _embedder

    try:
        embedder = BGEEmbedder()
        # 真正编码一次，避免模型文件损坏时到入库才失败
        embedder.embed_documents(["初始化"])
        _embedder = embedder
        logger.info("Embedding 使用 BGE: %s", settings.embedding_path_abs)
    except Exception as exc:
        logger.warning("BGE 加载失败（%s），降级 hash-ngram", exc)
        _embedder = HashEmbedder()
    return _embedder


def embedding_provider() -> str:
    return build_embedder().name


def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return build_embedder().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    return build_embedder().embed_query(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """两个向量的余弦相似度；已归一化时等价于点积。"""
    return float(np.dot(a, b))
