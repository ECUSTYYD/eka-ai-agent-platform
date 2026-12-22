"""RAG 离线评估：用金标数据集量化系统效果，产出可写进简历的指标。

四类指标：
  1. 检索质量：Recall@1 / Recall@3 / MRR（只跑检索，不花 LLM 钱）
  2. 回答质量：可答题答案准确率（关键词命中）
  3. 安全质量：不可答题的拒答正确率、幻觉率
  4. 性能成本：平均/P95 延迟、平均 token 消耗

运行：.venv/Scripts/python.exe eval/eval_rag.py
结果：控制台看板 + eval/eval_result.json
"""

import asyncio
import json
import statistics
from pathlib import Path

from app.db.database import close_pool, init_pool
from app.rag.retriever import hybrid_search
from app.rag.service import answer_question
from eval.eval_dataset import EVAL_DATASET

# 判定模型"老实拒答"的话术信号
REFUSAL_MARKERS = ["无法回答", "没有相关", "未检索", "资料中没有", "没有找到", "暂无"]


def hit_terms(text: str, terms: list[str]) -> bool:
    """关键词命中：terms 中任一出现在 text 里即算命中。"""
    return any(t in text for t in terms)


def eval_retrieval() -> dict:
    """只评估检索层：对每个问题跑混合检索，统计 Recall@k 与 MRR。"""
    recall1 = recall3 = 0
    reciprocal_ranks: list[float] = []
    n = len(EVAL_DATASET)

    for case in EVAL_DATASET:
        if not case["answerable"]:
            continue  # 不可答题不参与检索召回率统计
        parents = hybrid_search(case["question"])
        contents = [p.content for p in parents]

        # 第一个相关 parent 的排名（从 1 开始）
        first_rank = next(
            (i + 1 for i, c in enumerate(contents) if hit_terms(c, case["retrieval_terms"])),
            None,
        )
        if first_rank is not None:
            reciprocal_ranks.append(1.0 / first_rank)
            if first_rank == 1:
                recall1 += 1
            if first_rank <= 3:
                recall3 += 1
        else:
            reciprocal_ranks.append(0.0)

    answerable = sum(1 for c in EVAL_DATASET if c["answerable"])
    return {
        "Recall@1": round(recall1 / answerable, 4),
        "Recall@3": round(recall3 / answerable, 4),
        "MRR": round(statistics.mean(reciprocal_ranks), 4),
        "可答样本数": answerable,
    }


async def eval_end_to_end() -> dict:
    """评估端到端 RAG 问答：准确率、拒答、延迟、成本。"""
    correct = 0
    refusal_correct = 0
    hallucinations = 0
    latencies: list[int] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    answerable_n = unanswerable_n = 0

    for case in EVAL_DATASET:
        result = await answer_question(case["question"])
        answer = result["answer"]
        latencies.append(result["latency_ms"])
        prompt_tokens.append(result["prompt_tokens"])
        completion_tokens.append(result["completion_tokens"])

        if case["answerable"]:
            answerable_n += 1
            if hit_terms(answer, case["expected_terms"]):
                correct += 1
        else:
            unanswerable_n += 1
            if any(marker in answer for marker in REFUSAL_MARKERS):
                refusal_correct += 1
            else:
                hallucinations += 1  # 资料里没有却硬答 = 幻觉

    def p95(data: list[int]) -> int:
        if not data:
            return 0
        s = sorted(data)
        idx = max(0, round(len(s) * 0.95) - 1)
        return s[idx]

    return {
        "答案准确率": round(correct / answerable_n, 4),
        "拒答正确率": round(refusal_correct / unanswerable_n, 4) if unanswerable_n else None,
        "幻觉率": round(hallucinations / unanswerable_n, 4) if unanswerable_n else None,
        "平均延迟ms": round(statistics.mean(latencies), 1),
        "P95延迟ms": p95(latencies),
        "平均输入token": round(statistics.mean(prompt_tokens), 1),
        "平均输出token": round(statistics.mean(completion_tokens), 1),
        "总样本数": len(EVAL_DATASET),
    }


async def main():
    init_pool()
    print("=" * 60)
    print("RAG 评估开始（检索层 + 端到端）")
    print("=" * 60)

    retrieval_metrics = eval_retrieval()
    e2e_metrics = await eval_end_to_end()

    report = {"检索指标": retrieval_metrics, "端到端指标": e2e_metrics}

    print("\n【检索指标】")
    for k, v in retrieval_metrics.items():
        print(f"  {k:12}: {v}")
    print("\n【端到端指标】")
    for k, v in e2e_metrics.items():
        print(f"  {k:12}: {v}")

    out = Path("eval/eval_result.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n指标已保存：{out}")
    close_pool()


if __name__ == "__main__":
    asyncio.run(main())
