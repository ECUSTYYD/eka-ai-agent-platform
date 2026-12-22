"""Agent 运行入口：真实 LangGraph ReAct + 无 LLM 时的透明本地演示。"""

from __future__ import annotations

import asyncio
import re
import time
import uuid

from langchain_core.messages import HumanMessage

from app.agent.graph import get_agent_graph
from app.agent.tools import get_current_time, safe_calculate
from app.agent.trace import retrieval_sources_var, trace_events_var
from app.core.context import current_tenant_id, tenant_id_var
from app.core.logger import logger, trace_id_var
from app.db import database
from app.rag.retriever import debug_search
from app.rag.service import answer_question, build_sources, filter_sources_by_citations
from app.config import settings

_CN_DIGITS = {
    "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
    "五": "5", "六": "6", "七": "7", "八": "8", "九": "9",
}


def is_time_question(question: str) -> bool:
    # 不能只看“几点”：食堂几点开饭、上班几点打卡仍是知识/制度问题
    return bool(re.search(
        r"现在.*(几点|时间)|当前.*(几点|时间)|今天.*(几号|日期|周几|星期几)|"
        r"^(今天|今日).*(周几|星期几|几号)|周几|星期几|现在时间",
        question,
    ))


def _discount_factor(raw: str) -> float | None:
    digits = "".join(_CN_DIGITS.get(ch, ch) for ch in raw)
    if not digits.isdigit():
        return None
    if len(digits) == 1:
        return int(digits) / 10
    return int(digits[:2]) / 100


def local_math_expression(question: str) -> str:
    """把演示中常见中文算式归一为安全表达式；无法确定时返回空串。"""
    text = question.strip()
    text = re.sub(r"^(请问|帮我|请|麻烦)?\s*(计算|算一下|算一算)\s*", "", text)
    text = re.sub(
        r"(是多少钱|是多少|等于多少|一共多少|总共多少|一共|总共|等于|多少钱|呢|[?？])\s*$",
        "",
        text,
    ).strip()

    factor = None
    match = re.search(r"打\s*([一二三四五六七八九\d]+)\s*折", text)
    if match:
        factor = _discount_factor(match.group(1))
        if factor is None:
            return ""
        text = (text[:match.start()] + text[match.end():]).strip()

    text = text.replace("然后", "").replace("再", "")
    for source, target in [
        ("加上", "+"), ("加", "+"), ("减去", "-"), ("减", "-"),
        ("乘以", "*"), ("乘", "*"), ("除以", "/"), ("除", "/"),
    ]:
        text = text.replace(source, target)
    text = text.strip()
    if factor is not None:
        if not text:
            return ""
        text = f"({text})*{factor}"
    if (
        re.fullmatch(r"[\d\s.+\-*/()%]+", text)
        and re.search(r"\d", text)
        and re.search(r"[+\-*/%]", text)
    ):
        return text
    return ""


def route_local(question: str) -> str:
    if local_math_expression(question):
        return "math"
    if is_time_question(question):
        return "general"
    return "knowledge"


def _new_turn_messages(messages: list, question: str) -> list:
    """checkpoint 会带回历史消息；只取本次问题之后的新消息统计 token/工具。"""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.__class__.__name__ == "HumanMessage" and str(getattr(msg, "content", "")) == question:
            return messages[idx + 1:]
    return messages


async def run_local_agent(
    question: str,
    thread_id: str,
    agent_name: str,
    *,
    fallback_reason: str | None = None,
    route_source: str = "rules",
    tenant_id: str | None = None,
) -> dict:
    """确定性工具演示：只用于无 LLM/LLM 故障，不宣称模型自主决策。"""
    started = time.perf_counter()
    events: list[dict] = []
    token = trace_events_var.set(events)
    sources: list[dict] = []
    prompt_tokens = completion_tokens = 0
    reason = fallback_reason or "未配置 LLM_API_KEY，使用本地规则与工具演示"
    tenant_id = tenant_id or current_tenant_id()
    try:
        route = route_local(question)
        events.append({
            "type": "route", "name": "supervisor" if agent_name else "router",
            "status": "ok", "summary": f"规则分诊 → {route}", "route_source": route_source,
        })
        if route == "math":
            expression = local_math_expression(question)
            tool_started = time.perf_counter()
            try:
                value = safe_calculate(expression)
                answer = f"计算结果：{expression} = {value}"
                status = "ok"
            except Exception as exc:
                answer = f"没有识别到可计算的合法算式：{exc}"
                status = "error"
            events.append({
                "type": "tool", "name": "calculator", "step": 1, "status": status,
                "duration_ms": int((time.perf_counter() - tool_started) * 1000),
                "args": {"expression": expression}, "summary": answer[:240],
            })
            used_tools = ["calculator"]
            steps = 1
        elif route == "general" and is_time_question(question):
            tool_started = time.perf_counter()
            answer = get_current_time.invoke({})
            events.append({
                "type": "tool", "name": "get_current_time", "step": 1, "status": "ok",
                "duration_ms": int((time.perf_counter() - tool_started) * 1000),
                "args": {}, "summary": answer,
            })
            used_tools = ["get_current_time"]
            steps = 1
        else:
            search_started = time.perf_counter()
            # 检索（向量/BM25/精排 + 可能的 Redis 首次连接）是同步阻塞重活，
            # 丢到线程池执行，避免卡住 FastAPI 事件循环
            debug = await asyncio.to_thread(debug_search, question, tenant_id=tenant_id)
            sources = build_sources(debug.get("parents") or [], tenant_id=tenant_id)
            events.append({
                "type": "retrieval", "name": "hybrid_search", "step": 1, "status": "ok",
                "duration_ms": int((time.perf_counter() - search_started) * 1000),
                "summary": f"向量/BM25 → RRF → 精排 → {len(sources)} 个 parent 证据",
                "debug": {
                    "vector_count": len(debug.get("vector") or []),
                    "keyword_count": len(debug.get("keyword") or []),
                    "rrf_count": len(debug.get("rrf") or []),
                },
            })
            result = await answer_question(
                question, tenant_id, debug=debug, write_log=False, engine="local_demo",
                agent=agent_name or None, thread_id=thread_id, trace=events,
            )
            answer = result["answer"]
            sources = result["sources"]
            used_tools = ["search_knowledge_base"] if sources else []
            steps = 1

        latency_ms = int((time.perf_counter() - started) * 1000)
        retrieved_ids = [s["chunk_id"] for s in sources]
        database.insert_query_log(
            tenant_id=tenant_id,
            trace_id=trace_id_var.get(), question=question, answer=answer, retrieved_ids=retrieved_ids,
            prompt_tokens=0, completion_tokens=0, latency_ms=latency_ms,
            engine="local_demo", agent=agent_name or None, thread_id=thread_id,
            trace=events, sources=sources, route_source=route_source,
            fallback_reason=reason,
        )
        return {
            "answer": answer, "thread_id": thread_id, "steps": steps,
            "used_tools": used_tools, "agent": agent_name or None,
            "engine": "local_demo", "route_source": route_source,
            "latency_ms": latency_ms, "prompt_tokens": 0, "completion_tokens": 0,
            "sources": sources, "trace": events, "fallback_reason": reason,
        }
    finally:
        trace_events_var.reset(token)


async def run_agent(
    question: str,
    thread_id: str | None = None,
    tenant_id: str | None = None,
) -> dict:
    thread_id = thread_id or str(uuid.uuid4())
    tenant_id = tenant_id or current_tenant_id()
    if not settings.llm_configured:
        return await run_local_agent(question, thread_id, "", tenant_id=tenant_id)

    started = time.perf_counter()
    events: list[dict] = []
    token = trace_events_var.set(events)
    sources_token = retrieval_sources_var.set([])
    tenant_token = tenant_id_var.set(tenant_id)
    try:
        graph = await get_agent_graph()
        config = {"configurable": {"thread_id": thread_id}}
        final_state = await graph.ainvoke(
            {"messages": [HumanMessage(content=question)], "step_count": 0}, config=config
        )
        messages = final_state["messages"]
        answer = messages[-1].content
        current_messages = _new_turn_messages(messages, question)
        used_tools = [
            m.name for m in current_messages if m.__class__.__name__ == "ToolMessage"
        ]
        latency_ms = int((time.perf_counter() - started) * 1000)

        # 只统计本轮新增 AI 消息的 token，避免多轮 checkpoint 重复累计
        prompt_tokens = completion_tokens = 0
        for message in current_messages:
            if message.__class__.__name__ != "AIMessage":
                continue
            usage = getattr(message, "usage_metadata", None) or {}
            prompt_tokens += int(usage.get("input_tokens", 0))
            completion_tokens += int(usage.get("output_tokens", 0))

        raw_sources = retrieval_sources_var.get() or []
        sources: list[dict] = []
        citation_note = None
        if raw_sources:
            sources, citation_note = filter_sources_by_citations(str(answer), raw_sources)

        database.insert_query_log(
            tenant_id=tenant_id,
            trace_id=trace_id_var.get(), question=question, answer=str(answer), retrieved_ids=[],
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency_ms, engine="llm", thread_id=thread_id, trace=events,
            sources=sources,
        )
        return {
            "answer": answer, "thread_id": thread_id,
            "steps": final_state.get("step_count", 0), "used_tools": used_tools,
            "agent": None, "engine": "llm", "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "sources": sources, "trace": events, "citation_note": citation_note,
        }
    except Exception as exc:
        logger.warning("LLM Agent 执行失败，降级本地演示: %s", exc)
        reason = f"LLM 调用失败：{type(exc).__name__}"
        return await run_local_agent(
            question, thread_id, "", fallback_reason=reason, tenant_id=tenant_id
        )
    finally:
        trace_events_var.reset(token)
        retrieval_sources_var.reset(sources_token)
        tenant_id_var.reset(tenant_token)


async def run_agent_stream(
    question: str,
    thread_id: str | None = None,
    tenant_id: str | None = None,
):
    """SSE 流式：LLM 模式用 LangGraph astream 真 token 推送；本地模式整段输出并标注。"""
    thread_id = thread_id or str(uuid.uuid4())
    tenant_id = tenant_id or current_tenant_id()
    if not settings.llm_configured:
        result = await run_local_agent(question, thread_id, "", tenant_id=tenant_id)
        yield {"event": "meta", "thread_id": thread_id, "engine": "local_demo"}
        yield {"event": "token", "data": str(result["answer"])}
        yield {"event": "done", "thread_id": thread_id, "engine": "local_demo"}
        return

    yield {"event": "meta", "thread_id": thread_id, "engine": "llm"}
    started = time.perf_counter()
    events: list[dict] = []
    token = trace_events_var.set(events)
    sources_token = retrieval_sources_var.set([])
    tenant_token = tenant_id_var.set(tenant_id)
    answer_parts: list[str] = []
    sent = False
    try:
        graph = await get_agent_graph()
        initial_state = {
            "messages": [HumanMessage(content=question)],
            "step_count": 0,
        }
        config = {"configurable": {"thread_id": thread_id}}
        async for chunk, metadata in graph.astream(
            initial_state, config=config, stream_mode="messages"
        ):
            # 只转发 agent 思考节点产生的文本，工具消息不对用户直出
            if metadata.get("langgraph_node") != "agent":
                continue
            piece = getattr(chunk, "content", "")
            if piece:
                sent = True
                answer_parts.append(str(piece))
                yield {"event": "token", "data": piece}

        answer = "".join(answer_parts)
        raw_sources = retrieval_sources_var.get() or []
        sources: list[dict] = []
        citation_note = None
        if raw_sources:
            sources, citation_note = filter_sources_by_citations(answer, raw_sources)
        latency_ms = int((time.perf_counter() - started) * 1000)
        database.insert_query_log(
            tenant_id=tenant_id,
            trace_id=trace_id_var.get(), question=question, answer=answer, retrieved_ids=[],
            prompt_tokens=0, completion_tokens=0, latency_ms=latency_ms,
            engine="llm", thread_id=thread_id, trace=events, sources=sources,
        )
        yield {"event": "done", "thread_id": thread_id, "engine": "llm"}
    except Exception as exc:
        logger.warning("Agent 流式执行失败，降级本地演示: %s", exc)
        result = await run_local_agent(
            question, thread_id, "",
            fallback_reason=f"LLM 流式调用失败：{type(exc).__name__}",
            tenant_id=tenant_id,
        )
        prefix = "" if not sent else "\n（流式输出中断，已切换本地演示）\n"
        yield {"event": "token", "data": prefix + str(result["answer"])}
        yield {"event": "done", "thread_id": thread_id, "engine": "local_demo"}
    finally:
        trace_events_var.reset(token)
        retrieval_sources_var.reset(sources_token)
        tenant_id_var.reset(tenant_token)
