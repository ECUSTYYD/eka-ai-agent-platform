"""Supervisor 多智能体：LLM 分诊 + 白名单容错；无 LLM 时使用规则分诊。"""

from __future__ import annotations

import time
import uuid

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.service import route_local, run_local_agent
from app.agent.trace import retrieval_sources_var, trace_events_var
from app.config import settings
from app.core.context import current_tenant_id, tenant_id_var
from app.core.llm import llm_invoke
from app.core.logger import logger, trace_id_var
from app.db import database
from app.multi_agent.agents import get_specialized_agents
from app.multi_agent.prompts import SUPERVISOR_PROMPT
from app.rag.service import filter_sources_by_citations

VALID_AGENTS = ("knowledge", "math", "general")


async def route_to_agent(question: str) -> tuple[str, str, int, int]:
    """返回 (专家名, 路由来源, Supervisor 输入 token, 输出 token)。"""
    if not settings.llm_configured:
        return route_local(question), "rules", 0, 0
    try:
        response = await llm_invoke([
            SystemMessage(content="你是任务调度员，只输出专家名称，不要解释。"),
            HumanMessage(content=SUPERVISOR_PROMPT + "\n\n用户问题：" + question),
        ])
        usage = getattr(response, "usage_metadata", None) or {}
        prompt_tokens = int(usage.get("input_tokens", 0))
        completion_tokens = int(usage.get("output_tokens", 0))
        name = str(response.content).strip().lower()
        if name not in VALID_AGENTS:
            logger.warning("Supervisor 返回未知专家，降级 general", raw=name)
            return "general", "fallback", prompt_tokens, completion_tokens
        return name, "llm", prompt_tokens, completion_tokens
    except Exception as exc:
        logger.warning("Supervisor 分诊失败，使用规则路由: %s", exc)
        return route_local(question), "rules_fallback", 0, 0


async def run_multi_agent(
    question: str,
    thread_id: str | None = None,
    tenant_id: str | None = None,
) -> dict:
    thread_id = thread_id or str(uuid.uuid4())
    tenant_id = tenant_id or current_tenant_id()
    agent_name, route_source, supervisor_prompt_tokens, supervisor_completion_tokens = (
        await route_to_agent(question)
    )

    if not settings.llm_configured or route_source == "rules_fallback":
        reason = None
        if settings.llm_configured and route_source == "rules_fallback":
            reason = "Supervisor LLM 分诊失败，已使用规则路由"
        return await run_local_agent(
            question, thread_id, agent_name,
            fallback_reason=reason, route_source=route_source, tenant_id=tenant_id,
        )

    started = time.perf_counter()
    events: list[dict] = [{
        "type": "route", "name": "supervisor", "status": "ok",
        "summary": f"LLM 分诊 → {agent_name}", "route_source": route_source,
    }]
    token = trace_events_var.set(events)
    sources_token = retrieval_sources_var.set([])
    tenant_token = tenant_id_var.set(tenant_id)
    try:
        agents = get_specialized_agents()
        final_state = await agents[agent_name].ainvoke(
            {"messages": [HumanMessage(content=question)], "step_count": 0},
            config={"configurable": {"thread_id": thread_id}},
        )
        messages = final_state["messages"]
        answer = messages[-1].content
        used_tools = [m.name for m in messages if m.__class__.__name__ == "ToolMessage"]
        # 多智能体总用量 = Supervisor 分诊 + 专家思考
        prompt_tokens = supervisor_prompt_tokens
        completion_tokens = supervisor_completion_tokens
        for message in messages:
            usage = getattr(message, "usage_metadata", None) or {}
            prompt_tokens += int(usage.get("input_tokens", 0))
            completion_tokens += int(usage.get("output_tokens", 0))

        raw_sources = retrieval_sources_var.get() or []
        sources: list[dict] = []
        citation_note = None
        if raw_sources:
            sources, citation_note = filter_sources_by_citations(str(answer), raw_sources)

        latency_ms = int((time.perf_counter() - started) * 1000)
        database.insert_query_log(
            tenant_id=tenant_id,
            trace_id=trace_id_var.get(), question=question, answer=str(answer), retrieved_ids=[],
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency_ms, engine="llm", agent=agent_name, thread_id=thread_id,
            trace=events, sources=sources, route_source=route_source,
        )
        return {
            "answer": answer, "thread_id": thread_id,
            "steps": final_state.get("step_count", 0), "used_tools": used_tools,
            "agent": agent_name, "engine": "llm", "route_source": route_source,
            "latency_ms": latency_ms, "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens, "sources": sources, "trace": events,
            "citation_note": citation_note,
        }
    except Exception as exc:
        logger.warning("多智能体执行失败，降级本地演示: %s", exc)
        reason = f"多智能体 LLM 执行失败：{type(exc).__name__}"
        return await run_local_agent(
            question, thread_id, agent_name,
            fallback_reason=reason, route_source="rules_fallback", tenant_id=tenant_id,
        )
    finally:
        trace_events_var.reset(token)
        retrieval_sources_var.reset(sources_token)
        tenant_id_var.reset(tenant_token)
