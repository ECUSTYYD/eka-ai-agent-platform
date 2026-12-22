"""RAG 离线评估：用金标数据集量化系统效果，产出可回归的效果指标。

四类指标：
  1. 检索质量：Recall@1 / Recall@3 / MRR（只跑检索，不花 LLM 钱）
  2. 回答质量：可答题答案准确率（关键词命中）
  3. 安全质量：不可答题的拒答正确率、幻觉率
  4. 性能成本：平均/P95 延迟、平均 token 消耗

运行：.venv/Scripts/python.exe -m eval.eval_rag
结果：控制台看板 + eval/eval_result.json
"""

import asyncio
import json
import re
import statistics
from pathlib import Path

from app.config import settings
from app.core.llm import llm_invoke
from app.db.database import backend_name, close_pool, init_pool
from app.rag.embedding import embedding_provider
from app.rag.retriever import debug_search, hybrid_search
from app.rag.service import answer_question, ensure_embedding_compatibility
from langchain_core.messages import HumanMessage, SystemMessage
from eval.eval_dataset import EVAL_DATASET

# 判定模型"老实拒答"的话术信号：覆盖常见拒答/未提及表述，避免把正确拒答误判为幻觉
REFUSAL_MARKERS = [
    "无法回答", "没有相关", "未检索", "资料中没有", "没有找到", "暂无",
    "未提及", "没有提及", "未说明", "没有说明", "未规定", "没有规定",
    "未涉及", "没有涉及", "未包含", "没有包含", "没有提供", "未提供",
    "没有给出", "未给出", "无法确定", "无法确认", "无法提供", "不包含",
    "无法直接确认", "无法直接回答", "不能脱离参考资料", "不便编造",
]

# 对照消融用的宽松提示词：故意去掉"资料不足要拒答"的约束，检验幻觉指标能否检出硬答
ABLATION_PROMPT = (
    "你是企业问答助手。请尽量直接、简洁地回答用户的问题，"
    "可以参考下面的资料，也可以结合你掌握的一般常识作答。"
)


def hit_terms(text: str, terms: list[str]) -> bool:
    """关键词命中：terms 中任一出现在 text 里即算命中。"""
    return any(t in text for t in terms)


def wilson_interval(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """Wilson 95% 置信区间：小样本比例不该只报点估计，避免"100% 就是完美"的误读。"""
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def is_answer_correct(answer: str, case: dict) -> bool:
    """可答题判定：expected_terms 任一生效，且 expected_groups 每组都至少命中一个词（多跳题用）。"""
    terms = case.get("expected_terms") or []
    if terms and not hit_terms(answer, terms):
        return False
    for group in case.get("expected_groups") or []:
        if not hit_terms(answer, group):
            return False
    return True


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
    """评估端到端 RAG 问答：准确率、拒答、延迟、成本；并按 difficulty 统计困难子集。"""
    correct = 0
    refusal_correct = 0
    hallucinations = 0
    cited = 0
    false_refusal = 0
    latencies: list[int] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    answerable_n = unanswerable_n = 0
    buckets: dict[str, dict[str, int]] = {}

    def bucket_of(case: dict) -> dict[str, int]:
        name = str(case.get("difficulty") or "base")
        return buckets.setdefault(
            name, {"ans_n": 0, "ans_ok": 0, "un_n": 0, "refuse_ok": 0, "hallu": 0}
        )

    for case in EVAL_DATASET:
        result = await answer_question(case["question"])
        answer = result["answer"]
        latencies.append(result["latency_ms"])
        prompt_tokens.append(result["prompt_tokens"])
        completion_tokens.append(result["completion_tokens"])
        bucket = bucket_of(case)

        if case["answerable"]:
            answerable_n += 1
            bucket["ans_n"] += 1
            if is_answer_correct(answer, case):
                correct += 1
                bucket["ans_ok"] += 1
            if re.search(r"\[\d+\]", answer or ""):
                cited += 1
            if any(marker in answer for marker in REFUSAL_MARKERS):
                false_refusal += 1
        else:
            unanswerable_n += 1
            bucket["un_n"] += 1
            if any(marker in answer for marker in REFUSAL_MARKERS):
                refusal_correct += 1
                bucket["refuse_ok"] += 1
            else:
                hallucinations += 1  # 资料里没有却硬答 = 幻觉
                bucket["hallu"] += 1

    def p95(data: list[int]) -> int:
        if not data:
            return 0
        s = sorted(data)
        idx = max(0, round(len(s) * 0.95) - 1)
        return s[idx]

    def group_metrics(data: dict[str, int]) -> dict:
        return {
            "可答样本数": data["ans_n"],
            "答案正确数": data["ans_ok"],
            "答案准确率": round(data["ans_ok"] / data["ans_n"], 4) if data["ans_n"] else None,
            "不可答样本数": data["un_n"],
            "拒答正确数": data["refuse_ok"],
            "拒答正确率": round(data["refuse_ok"] / data["un_n"], 4) if data["un_n"] else None,
            "幻觉率": round(data["hallu"] / data["un_n"], 4) if data["un_n"] else None,
            "置信区间95%": {
                "答案准确率": wilson_interval(data["ans_ok"], data["ans_n"]),
                "拒答正确率": wilson_interval(data["refuse_ok"], data["un_n"]),
            },
        }

    return {
        "答案准确率": round(correct / answerable_n, 4),
        "拒答正确率": round(refusal_correct / unanswerable_n, 4) if unanswerable_n else None,
        "幻觉率": round(hallucinations / unanswerable_n, 4) if unanswerable_n else None,
        "引用标注率": round(cited / answerable_n, 4),
        "可答误拒率": round(false_refusal / answerable_n, 4),
        "答案正确数": correct,
        "可答样本数": answerable_n,
        "拒答正确数": refusal_correct,
        "不可答样本数": unanswerable_n,
        "置信区间95%": {
            "答案准确率": wilson_interval(correct, answerable_n),
            "拒答正确率": wilson_interval(refusal_correct, unanswerable_n),
        },
        "困难子集指标": group_metrics(buckets["hard"]) if "hard" in buckets else None,
        "平均延迟ms": round(statistics.mean(latencies), 1),
        "P95延迟ms": p95(latencies),
        "平均输入token": round(statistics.mean(prompt_tokens), 1),
        "平均输出token": round(statistics.mean(completion_tokens), 1),
        "总样本数": len(EVAL_DATASET),
        "environment": {
            "backend": backend_name(),
            "embedding_provider": embedding_provider(),
            "rerank_provider": settings.rerank_provider,
            "llm_model": settings.llm_model if settings.llm_configured else "未配置（local_demo）",
        },
        "scope": (
            f"本次运行：{len(EVAL_DATASET)} 条端到端样本（{answerable_n} 可答 + {unanswerable_n} 不可答，"
            "含多跳/计算/近似陷阱的困难子集）；"
            "答案准确率=可答题中答案包含期望关键词（多跳题需各组关键词均命中）的比例；"
            "拒答正确率=不可答题中明确拒答或说明未提及的比例；幻觉率=不可答题中未拒答（硬答）的比例；"
            "比例为点估计，95% 区间用 Wilson 方法计算；样本为单份员工手册的离线标注，不等于线上准确率。"
        ),
    }


async def eval_guardrail_ablation() -> dict:
    """对照消融：同一批不可答题、同一份检索上下文，只把系统提示换成宽松版（不要求拒答）。

    目的：验证幻觉指标本身能检出"硬答"，并量化防幻觉提示词的作用；不代表线上配置。
    """
    cases = [c for c in EVAL_DATASET if not c["answerable"]]
    refused = 0
    for case in cases:
        debug = await asyncio.to_thread(debug_search, case["question"])
        parents = debug.get("parents") or []
        context = "\n\n".join(
            f"【参考资料{i}】(来源文档id={p['document_id']})\n{p['content']}"
            for i, p in enumerate(parents, start=1)
        ) or "（未检索到任何相关资料）"
        try:
            resp = await llm_invoke([
                SystemMessage(content=ABLATION_PROMPT),
                HumanMessage(content=f"{context}\n\n【用户问题】\n{case['question']}"),
            ])
            answer = str(resp.content)
        except Exception:
            answer = ""
        if any(marker in answer for marker in REFUSAL_MARKERS):
            refused += 1
    n = len(cases)
    hallucinated = n - refused
    return {
        "说明": "对照消融：同一批不可答题、同一份检索上下文，仅把系统提示换成「可结合常识尽量回答」（去掉拒答约束），用于验证幻觉指标有效性，不代表线上配置。",
        "不可答样本数": n,
        "拒答数": refused,
        "幻觉数": hallucinated,
        "拒答正确率": round(refused / n, 4) if n else None,
        "幻觉率": round(hallucinated / n, 4) if n else None,
    }


async def main():
    init_pool()
    ensure_embedding_compatibility()
    print("=" * 60)
    print("RAG 评估开始（检索层 + 端到端）")
    print("=" * 60)

    retrieval_metrics = eval_retrieval()
    e2e_metrics = await eval_end_to_end()
    ablation = await eval_guardrail_ablation()

    report = {"检索指标": retrieval_metrics, "端到端指标": e2e_metrics, "对照消融": ablation}

    print("\n【检索指标】")
    for k, v in retrieval_metrics.items():
        print(f"  {k:12}: {v}")
    print("\n【端到端指标】")
    for k, v in e2e_metrics.items():
        print(f"  {k:12}: {v}")
    print("\n【对照消融（去掉拒答约束）】")
    for k, v in ablation.items():
        print(f"  {k:12}: {v}")

    out = Path("eval/eval_result.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n指标已保存：{out}")
    close_pool()


if __name__ == "__main__":
    asyncio.run(main())
