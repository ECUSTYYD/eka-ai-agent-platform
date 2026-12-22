"""精排（Rerank）：RRF 融合后对候选重排序，把最相关的顶到第 1。

两阶段检索链路：
  向量召回 ∥ BM25 召回 → RRF 融合（只看名次）→ Rerank（联合语义打分）→ 回溯 parent

为什么 RRF 之后还要 Rerank：
  RRF 只利用「排名」信息，丢掉了相关度强弱；且两路召回都是各自独立编码，
  query 与文档从未真正「对看过」。交叉编码器把二者拼接后过一次模型，
  能判断细粒度相关性，是提升 Top-1 准确率的关键一步。

实现两种（工厂自动降级）：
- model：fastembed 交叉编码器（bge-reranker-base），效果最好
- lexical：零依赖降级，3-gram 短语覆盖率 + 词命中率
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # 仅类型检查时导入，避免与 retriever 循环依赖
    from app.rag.retriever import RetrievedChunk

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

logger = logging.getLogger(__name__)

_CLEAN_RE = re.compile(r"[^\u4e00-\u9fa5a-z0-9]+")
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+")


def _clean(text: str) -> str:
    return _CLEAN_RE.sub("", (text or "").lower())


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, chunks: list["RetrievedChunk"], top_k: int) -> list["RetrievedChunk"]: ...


class LexicalReranker:
    """零依赖精排：保证没有模型的环境也能跑二阶段检索。"""

    name = "lexical-rerank"

    def score(self, query: str, content: str) -> float:
        q_clean = _clean(query)
        if not q_clean:
            return 0.0
        q_tokens = _tokens(query)
        d_tokens = _tokens(content)
        coverage = len(q_tokens & d_tokens) / len(q_tokens) if q_tokens else 0.0

        grams = [q_clean[i : i + 3] for i in range(max(0, len(q_clean) - 2))] or [q_clean]
        d_clean = _clean(content)
        phrase = sum(1 for g in grams if g in d_clean) / len(grams)
        return 0.55 * coverage + 0.45 * phrase

    def rerank(self, query: str, chunks: list["RetrievedChunk"], top_k: int) -> list["RetrievedChunk"]:
        scored = [(self.score(query, chunk.content), chunk) for chunk in chunks]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [replace(chunk, score=score) for score, chunk in scored[:top_k]]


class FastEmbedReranker:
    """交叉编码器精排：同时编码 query 与文档，细粒度判断相关性。"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # 延迟导入

        self._model = TextCrossEncoder(model_name=model_name)
        self.name = f"fastembed-rerank:{model_name}"

    def rerank(self, query: str, chunks: list["RetrievedChunk"], top_k: int) -> list["RetrievedChunk"]:
        if not chunks:
            return []
        contents = [chunk.content for chunk in chunks]
        raw = [float(s) for s in self._model.rerank(query, contents)]
        low, high = min(raw), max(raw)
        span = (high - low) or 1.0
        scored = [((s - low) / span, chunk) for s, chunk in zip(raw, chunks)]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [replace(chunk, score=score) for score, chunk in scored[:top_k]]


def build_reranker(provider: str = "lexical", model_name: str = "BAAI/bge-reranker-base") -> Reranker:
    """构建精排器：lexical 零依赖；model 强制模型；auto 优先模型、失败降级。"""
    provider = (provider or "lexical").lower()
    if provider == "lexical":
        return LexicalReranker()
    if provider == "model":
        return FastEmbedReranker(model_name)
    try:
        reranker = FastEmbedReranker(model_name)
        logger.info("Rerank 使用交叉编码器：%s", reranker.name)
        return reranker
    except Exception as exc:  # noqa: BLE001 - 降级路径必须兜住所有异常
        logger.warning("交叉编码器不可用（%s），回退词法精排", exc)
        return LexicalReranker()
