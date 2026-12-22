"""RAG 入库与问答总装：解析 → 父子分块 → 向量化 → 存储 → 混合检索 → 引用回答。"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.core import cache
from app.core.llm import llm_invoke
from app.core.logger import logger, trace_id_var
from app.db import database
from app.rag.embedding import embed_documents, embedding_provider
from app.rag.parser import parse_file
from app.rag.retriever import debug_search, hybrid_search
from app.rag.splitter import hierarchical_split

SYSTEM_PROMPT = """你是企业制度问答助手。请严格依据下方【参考资料】回答用户问题。

规则：
1. 只能使用参考资料中的信息，每个事实后用 [编号] 标注来源，如 [1]。
2. 如果资料不足以回答问题，直接说"根据现有资料，我无法回答该问题"，不要编造。
3. 回答简洁准确，不要复述无关内容。"""

REFUSAL = "根据现有资料，我无法回答该问题。建议咨询行政或 HR 确认。"


def ingest_document(
    file_path: str,
    source: str,
    title: str | None = None,
    tenant_id: str = "default",
) -> dict:
    """入库并返回统计；相同 source + 内容 hash 不重复写入。"""
    started = time.perf_counter()
    text = parse_file(file_path)
    if not text.strip():
        raise ValueError("文档内容为空，未入库")

    content_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
    existing = database.find_document_by_hash(tenant_id, source, content_hash)
    if existing:
        logger.info("文档内容未变化，跳过入库", doc_id=existing, source=source)
        return {"doc_id": existing, "filename": source, "chunks": 0, "duplicated": True}

    chunks = hierarchical_split(
        text,
        parent_size=settings.chunk_size * 4,
        child_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )
    parents = [
        {"content": c.content, "token_count": c.token_count}
        for c in chunks if c.level == 1
    ]
    children = [c for c in chunks if c.level == 2]
    vectors = embed_documents([c.content for c in children]) if children else []
    child_rows = [
        {
            "content": child.content,
            "token_count": child.token_count,
            "parent_index": child.parent_index,
            "embedding": vec,
        }
        for child, vec in zip(children, vectors)
    ]

    doc_id = database.create_document_with_chunks(
        tenant_id=tenant_id,
        source=source,
        title=title or source,
        text=text,
        content_hash=content_hash,
        parents=parents,
        children=child_rows,
    )
    database.set_meta("embedding_provider", embedding_provider())
    cache.invalidate_retrieval_cache(tenant_id)
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("文档入库完成", doc_id=doc_id, parents=len(parents), children=len(children), ms=elapsed)
    return {
        "doc_id": doc_id,
        "filename": source,
        "chunks": len(parents) + len(children),
        "duplicated": False,
        "elapsed_ms": elapsed,
    }


def _source_title(document_id: int, tenant_id: str = "default") -> str:
    for doc in database.list_documents(tenant_id):
        if int(doc["id"]) == int(document_id):
            return doc.get("title") or doc.get("source") or f"文档 {document_id}"
    return f"文档 {document_id}"


def build_sources(
    parents: list[dict],
    indices: list[int] | None = None,
    tenant_id: str = "default",
) -> list[dict]:
    """构造答案来源；indices 指定时保留原始引用编号（如 [2] 仍对应 index=2）。"""
    if indices is None:
        selected = [(idx, parent) for idx, parent in enumerate(parents, start=1)]
    else:
        seen: set[int] = set()
        selected = []
        for idx in indices:
            if idx in seen or not (1 <= idx <= len(parents)):
                continue
            seen.add(idx)
            selected.append((idx, parents[idx - 1]))
    return [
        {
            "index": idx,
            "chunk_id": p["chunk_id"],
            "document_id": p["document_id"],
            "title": _source_title(p["document_id"], tenant_id),
            "content": p["content"],
            "score": round(float(p.get("score") or 0), 4),
        }
        for idx, p in selected
    ]


def filter_sources_by_citations(answer: str, sources: list[dict]) -> tuple[list[dict], str | None]:
    """按答案中的 [n] 过滤来源；无引用或越界编号时返回空来源并给出提示。"""
    cited: list[int] = []
    for match in re.finditer(r"\[(\d+)\]", str(answer or "")):
        idx = int(match.group(1))
        if idx not in cited:
            cited.append(idx)
    valid_indices = {int(s["index"]) for s in sources}
    if not cited:
        return [], "模型回答未标注 [编号] 引用，未能锁定来源"
    selected = [s for s in sources if int(s["index"]) in cited]
    invalid = [idx for idx in cited if idx not in valid_indices]
    if not selected:
        return [], "回答中的引用编号越界或不在检索资料范围内，来源已清空"
    if invalid:
        return selected, f"忽略了越界引用编号 {invalid}"
    return selected, None


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[。！？!?；;])\s*", text or "") if s.strip()]


def _query_terms(question: str) -> list[str]:
    """提取用于抽取式回答的实词，避免把“公司/请问/多少”当成证据。"""
    stop = {
        "公司", "员工", "请问", "一下", "可以", "多少", "几天", "什么", "怎么",
        "如何", "是否", "有没有", "需要", "多久", "哪些", "这个", "那个", "我们",
        "几点", "开饭", "食堂",
    }
    # 先剔除整词虚词/问句模板，避免“公司食堂”残留出“司食”这类伪主题词
    cleaned = question
    for word in sorted(stop, key=len, reverse=True):
        cleaned = cleaned.replace(word, " ")
    chunks = re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z0-9]+", cleaned)
    terms = []
    for chunk in chunks:
        # 保留完整短词，长问句取所有相邻二元词，确保“年假”这类核心词不因步长被跳过
        if len(chunk) <= 4:
            terms.append(chunk)
        else:
            terms.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return [term for term in dict.fromkeys(terms) if term not in stop]


def local_extractive_answer(question: str, parents: list[dict]) -> tuple[str, list[int]]:
    """无 LLM 时的透明演示：从得分较高的原文中抽取相关句并加引用。

    这不是生成式推理，也不保证覆盖复杂问题；界面会明确标记 local_demo。
    """
    if not parents:
        return REFUSAL, []

    terms = _query_terms(question)
    candidates: list[tuple[int, int, str, int]] = []
    for p_idx, parent in enumerate(parents, start=1):
        for sent in _split_sentences(parent["content"]):
            if len(sent) < 4:
                continue
            hits = sum(1 for term in terms if term and term in sent)
            # 数字/单位问题优先保留含数字的制度句
            number_bonus = 1 if re.search(r"\d|一|两|三|五|十|半", sent) else 0
            score = hits * 3 + number_bonus
            # 必须命中问题主题词；不能只因原文含数字就把无关制度当成答案
            if hits > 0:
                candidates.append((score, p_idx, sent, parent["chunk_id"]))

    if not candidates:
        return REFUSAL, []

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score = candidates[0][0] if candidates else 0
    selected: list[tuple[int, str]] = []
    for score, p_idx, sent, _ in candidates:
        if score <= 0:
            continue
        # 第二句必须与最佳证据同样相关，避免把只重合“入职”的无关句子硬塞进答案
        if selected and score < max(6, best_score * 0.65):
            break
        if any(sent in old or old in sent for _, old in selected):
            continue
        selected.append((p_idx, sent))
        if len(selected) >= 2:
            break

    if not selected:
        return REFUSAL, []

    answer = "\n".join(f"{sent} [{p_idx}]" for p_idx, sent in selected)
    return answer, [p_idx for p_idx, _ in selected]


def _has_relevant_evidence(debug: dict) -> bool:
    reranked = debug.get("reranked") or []
    if not reranked:
        return False
    best = reranked[0]
    # 词法精排分或 RRF 排名信号；阈值故意低，避免把正常短问题误拒
    return float(best.get("score") or 0) >= 0.08 or float(best.get("rank") or 0) == 1


async def answer_question(
    question: str,
    tenant_id: str = "default",
    *,
    debug: dict | None = None,
    write_log: bool = True,
    engine: str | None = None,
    agent: str | None = None,
    thread_id: str | None = None,
    trace: list[dict] | None = None,
) -> dict:
    """RAG 问答闭环。默认仍尝试 LLM；无 Key/失败时由调用方决定演示降级。"""
    started = time.perf_counter()
    # 未传入 debug 时才实时检索；同步重活丢线程池，避免阻塞事件循环
    debug = debug or await asyncio.to_thread(debug_search, question, tenant_id=tenant_id)
    parents = debug.get("parents") or []
    answer, cited_indices = local_extractive_answer(question, parents)
    sources = build_sources(parents, cited_indices, tenant_id)
    context = "\n\n".join(
        f"【参考资料{i}】(来源文档id={p['document_id']})\n{p['content']}"
        for i, p in enumerate(parents, start=1)
    ) or "（未检索到任何相关资料）"

    prompt_tokens = completion_tokens = 0
    fallback_reason = None
    citation_note = None
    used_engine = engine or ("llm" if settings.llm_configured else "local_demo")

    if used_engine == "llm" and settings.llm_configured:
        try:
            resp = await llm_invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"{context}\n\n【用户问题】\n{question}"),
            ])
            answer = str(resp.content)
            usage = getattr(resp, "usage_metadata", None) or {}
            prompt_tokens = int(usage.get("input_tokens", 0))
            completion_tokens = int(usage.get("output_tokens", 0))
            # 解析答案中的 [n]，只保留被引用的来源；无引用/越界会给出 citation_note
            sources, citation_note = filter_sources_by_citations(
                str(answer), build_sources(parents, tenant_id=tenant_id)
            )
        except Exception as exc:
            logger.warning("RAG LLM 调用失败，降级本地演示回答: %s", exc)
            answer, cited_indices = local_extractive_answer(question, parents)
            sources = build_sources(parents, cited_indices, tenant_id)
            used_engine = "local_demo"
            fallback_reason = f"LLM 调用失败：{type(exc).__name__}"
    else:
        answer, cited_indices = local_extractive_answer(question, parents)
        sources = build_sources(parents, cited_indices, tenant_id)
        if not settings.llm_configured:
            fallback_reason = "未配置 LLM_API_KEY"

    latency_ms = int((time.perf_counter() - started) * 1000)
    retrieved_ids = [p["chunk_id"] for p in parents]
    trace = trace or []
    if write_log:
        database.insert_query_log(
            tenant_id=tenant_id,
            trace_id=trace_id_var.get(), question=question, answer=answer,
            retrieved_ids=retrieved_ids, prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens, latency_ms=latency_ms,
            engine=used_engine, agent=agent, thread_id=thread_id,
            trace=trace, sources=sources, fallback_reason=fallback_reason,
        )

    return {
        "answer": answer,
        "retrieved_ids": retrieved_ids,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "engine": used_engine,
        "sources": sources,
        "fallback_reason": fallback_reason,
        "citation_note": citation_note,
    }


def ensure_embedding_compatibility() -> int:
    """embedding 提供方变化时重建 child 向量，避免不同模型向量空间混用。"""
    provider = embedding_provider()
    stored = database.get_meta("embedding_provider")
    if stored == provider:
        return 0
    children = database.all_children_for_reembed()
    if not children:
        database.set_meta("embedding_provider", provider)
        return 0
    vectors = embed_documents([c["content"] for c in children])
    database.reembed_children({int(c["id"]): vec for c, vec in zip(children, vectors)})
    database.set_meta("embedding_provider", provider)
    logger.info("Embedding 提供方变化，已重建向量", old=stored, new=provider, count=len(children))
    return len(children)


def seed_demo_handbook(force: bool = False, tenant_id: str = "default") -> dict:
    """首次启动导入现有员工手册；force 仅用于重置当前租户的 SQLite 演示库。"""
    if force:
        database.reset_sqlite_demo(tenant_id)
        database.set_meta("embedding_provider", "")
        cache.invalidate_retrieval_cache(tenant_id)
    source_path = Path(__file__).resolve().parent.parent.parent / "lessons" / "data" / "handbook.txt"
    if not source_path.exists():
        raise FileNotFoundError(f"演示手册不存在: {source_path}")
    result = ingest_document(
        str(source_path),
        source="员工手册（演示数据）",
        title="员工手册",
        tenant_id=tenant_id,
    )
    counts = database.counts(tenant_id)
    return {**result, **counts}
