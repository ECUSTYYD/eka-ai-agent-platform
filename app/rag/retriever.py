"""混合检索：向量召回 + BM25 → RRF 融合 → 精排 → parent 回溯。

除最终 parent 外，debug_search 还返回每一步的候选和排名，供控制台展示。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from rank_bm25 import BM25Okapi

from app.config import settings
from app.core import cache
from app.db import database
from app.rag.embedding import embed_query
from app.rag.reranker import Reranker, build_reranker


@dataclass
class RetrievedChunk:
    chunk_id: int
    content: str
    document_id: int
    score: float = 0.0
    rank: int = 0


def _tokenize(text: str) -> list[str]:
    """中文按单字+二元词，英文/数字按整词；兼顾 BM25 精确匹配。"""
    chars = re.findall(r"[\u4e00-\u9fff]", (text or "").lower())
    words = re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
    return words + chars + ["".join(pair) for pair in zip(chars, chars[1:])]


def vector_search(query: str, top_k: int, tenant_id: str = "default") -> list[RetrievedChunk]:
    qvec = embed_query(query)
    rows = database.vector_search(qvec, top_k, tenant_id)
    return [
        RetrievedChunk(int(r["chunk_id"]), r["content"], int(r["document_id"]), float(r["score"]), idx + 1)
        for idx, r in enumerate(rows)
    ]


def keyword_search(query: str, top_k: int, tenant_id: str = "default") -> list[RetrievedChunk]:
    rows = database.corpus_children(tenant_id)
    if not rows:
        return []
    tokenized_corpus = [_tokenize(r["content"]) for r in rows]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(zip(rows, scores), key=lambda pair: pair[1], reverse=True)[:top_k]
    return [
        RetrievedChunk(int(r["id"]), r["content"], int(r["document_id"]), float(score), idx + 1)
        for idx, (r, score) in enumerate(ranked)
    ]


def rrf_fusion(ranked_lists: list[list[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    """RRF：score = Σ 1/(k + rank)，rank 从 1 开始；只依赖名次，可融合不同量纲。"""
    fused: dict[int, float] = {}
    pool: dict[int, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for item in ranked:
            rank = item.rank or 1
            fused[item.chunk_id] = fused.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
            pool[item.chunk_id] = item

    ordered_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)
    return [
        RetrievedChunk(
            cid, pool[cid].content, pool[cid].document_id, round(fused[cid], 6), idx + 1
        )
        for idx, cid in enumerate(ordered_ids)
    ]


def get_parent_chunks(child_ids: list[int], tenant_id: str = "default") -> list[RetrievedChunk]:
    rows = database.parents_for_children(child_ids, tenant_id)
    return [
        RetrievedChunk(r["chunk_id"], r["content"], r["document_id"], 0.0, idx + 1)
        for idx, r in enumerate(rows)
    ]


_reranker: Reranker | None = None


def _get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = build_reranker(getattr(settings, "rerank_provider", "lexical"))
    return _reranker


def _hit_dict(item: RetrievedChunk) -> dict:
    return {
        "chunk_id": item.chunk_id,
        "document_id": item.document_id,
        "content": item.content,
        "score": round(float(item.score), 6),
        "rank": item.rank,
    }


def debug_search(query: str, top_k: int | None = None, tenant_id: str = "default") -> dict:
    """执行完整检索并保留中间结果，供调试台和 Agent trace 使用。

    命中 Redis 缓存时直接返回整段结果；缓存不可用则透明降级为实时检索。
    """
    recall_k = top_k or settings.retrieve_top_k
    cache_key = cache.retrieval_cache_key(query, recall_k, tenant_id)
    cached = cache.cache_get(cache_key)
    if cached is not None:
        return cached

    rerank_limit = min(settings.rerank_top_n, top_k) if top_k else settings.rerank_top_n
    vec_hits = vector_search(query, recall_k, tenant_id)
    kw_hits = keyword_search(query, recall_k, tenant_id)
    fused = rrf_fusion([vec_hits, kw_hits])
    candidate_n = max(rerank_limit * 3, 20)
    candidates = fused[:candidate_n]
    reranked = _get_reranker().rerank(query, candidates, rerank_limit)
    for idx, item in enumerate(reranked, start=1):
        item.rank = idx

    child_scores = {item.chunk_id: item.score for item in reranked}
    parent_rows = database.parents_for_children([c.chunk_id for c in reranked], tenant_id)
    parents = []
    for r in parent_rows:
        child_ids = r.get("child_ids", [])
        parent_score = max((child_scores.get(cid, 0.0) for cid in child_ids), default=0.0)
        parents.append({
            "chunk_id": r["chunk_id"],
            "document_id": r["document_id"],
            "content": r["content"],
            "score": round(float(parent_score), 6),
            "child_ids": child_ids,
        })
    result = {
        "query": query,
        "vector": [_hit_dict(x) for x in vec_hits[:10]],
        "keyword": [_hit_dict(x) for x in kw_hits[:10]],
        "rrf": [_hit_dict(x) for x in fused[:10]],
        "reranked": [_hit_dict(x) for x in reranked],
        "parents": parents,
    }
    cache.cache_set(cache_key, result)
    return result


def hybrid_search(query: str, top_k: int | None = None, tenant_id: str = "default") -> list[RetrievedChunk]:
    """兼容旧接口：只返回 parent 块。"""
    debug = debug_search(query, top_k, tenant_id)
    return [
        RetrievedChunk(p["chunk_id"], p["content"], p["document_id"], p["score"], idx + 1)
        for idx, p in enumerate(debug["parents"])
    ]
