"""可从控制台运行的小样本检索评估；只做检索，不消耗 LLM Token。"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from app.db.database import backend_name
from app.rag.embedding import embedding_provider
from app.rag.retriever import hybrid_search
from eval.eval_dataset import EVAL_DATASET


def hit_terms(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def run_retrieval_eval(limit: int = 10, tenant_id: str = "default") -> dict:
    cases = [c for c in EVAL_DATASET if c.get("answerable")][:max(1, min(limit, 41))]
    rows = []
    reciprocal_ranks = []
    started = time.perf_counter()

    for case in cases:
        query_started = time.perf_counter()
        parents = hybrid_search(case["question"], tenant_id=tenant_id)
        rank = next(
            (idx for idx, parent in enumerate(parents, start=1)
             if hit_terms(parent.content, case["retrieval_terms"])),
            None,
        )
        hit = rank is not None
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        rows.append({
            "question": case["question"],
            "hit": hit,
            "rank": rank,
            "expected_terms": case["retrieval_terms"],
            "latency_ms": int((time.perf_counter() - query_started) * 1000),
            "retrieved": [
                {"chunk_id": p.chunk_id, "content": p.content[:220], "score": round(p.score, 4)}
                for p in parents[:3]
            ],
        })

    total = len(cases)
    backend = backend_name()
    provider = embedding_provider()
    return {
        "total": total,
        "answerable": total,
        "recall_at_1": round(sum(1 for r in rows if r["rank"] == 1) / total, 4),
        "recall_at_3": round(sum(1 for r in rows if r["rank"] and r["rank"] <= 3) / total, 4),
        "mrr": round(statistics.mean(reciprocal_ranks), 4),
        "avg_latency_ms": round(statistics.mean(r["latency_ms"] for r in rows), 1),
        "environment": {"backend": backend, "embedding_provider": provider},
        "scope": (
            f"本次运行：{total} 条可答人工标注问题；当前环境 backend={backend}、embedding={provider}；"
            "指标按 parent 首次命中排名计算，与历史参考分开，不等于生产全量效果"
        ),
        "items": rows,
    }


def historical_results() -> dict:
    root = Path(__file__).resolve().parent.parent.parent / "eval"
    retrieval_path = root / "eval_retrieval_result.json"
    e2e_path = root / "eval_result.json"
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8")) if retrieval_path.exists() else {}
    e2e = json.loads(e2e_path.read_text(encoding="utf-8")) if e2e_path.exists() else {}
    retrieval_count = retrieval.get("可答样本数", "未知")
    return {
        "retrieval": {
            **retrieval,
            "scope": (
                f"原环境历史参考：{retrieval_count} 条可答样本；来自 eval/eval_retrieval_result.json；"
                "原文件未记录当时 Embedding/reranker 配置，当前 SQLite/hash 演示环境结果可能不同"
            ),
        },
        "end_to_end": {
            **e2e,
            "scope": _e2e_scope(e2e),
        },
    }


def _e2e_scope(e2e: dict) -> str:
    """口径随 eval_result.json 实际样本数生成，避免写死旧样本量。"""
    metrics = e2e.get("端到端指标") if isinstance(e2e.get("端到端指标"), dict) else e2e
    total = metrics.get("总样本数")
    answerable = metrics.get("可答样本数")
    unanswerable = metrics.get("不可答样本数")
    if total and answerable is not None and unanswerable is not None:
        return (
            f"最近一次运行：{total} 条端到端样本（{answerable} 可答 + {unanswerable} 不可答），"
            "来自 eval/eval_result.json；单份员工手册离线标注，不等于线上准确率，不承诺跨环境复现"
        )
    return "历史参考：来自 eval/eval_result.json；样本与运行环境未记录，不承诺跨环境复现"
