"""一次请求内的 Agent 执行轨迹收集器（ContextVar，协程间隔离）。"""

from contextvars import ContextVar

trace_events_var: ContextVar[list[dict] | None] = ContextVar("agent_trace_events", default=None)
retrieval_sources_var: ContextVar[list[dict] | None] = ContextVar("retrieval_sources", default=None)


def record(event: dict) -> None:
    events = trace_events_var.get()
    if events is not None:
        events.append(event)
