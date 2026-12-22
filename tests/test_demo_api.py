"""面试演示版回归：零依赖数据链路、Agent 工具、监控、评测与安全。"""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import service as agent_service
from app.agent.service import _new_turn_messages, local_math_expression
from app.agent.tools import safe_calculate, search_knowledge_base
from app.agent.trace import retrieval_sources_var
from app.config import settings
from app.db import database
from app.db.database import _sqlite_conn, backend_name
from app.multi_agent import supervisor
from app.rag.service import filter_sources_by_citations, local_extractive_answer


def test_health_and_documents(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["backend"] == "sqlite"
    assert health["documents"] >= 1
    assert health["chunks"] > health["documents"]

    docs = client.get("/api/documents").json()
    assert docs["total"] >= 1
    assert docs["items"][0]["chunks"] > 0


def test_local_knowledge_answer_and_refusal(client):
    answer = client.post("/api/chat", json={
        "question": "入职满三年有几天年假？", "mode": "single"
    })
    assert answer.status_code == 200
    data = answer.json()
    assert data["engine"] == "local_demo"
    assert "10" in data["answer"] or "十" in data["answer"]
    assert data["sources"]
    assert any(event["type"] == "retrieval" for event in data["trace"])

    refusal = client.post("/api/chat", json={
        "question": "公司食堂几点开饭？", "mode": "single"
    }).json()
    assert "无法回答" in refusal["answer"]
    assert refusal["sources"] == []


def test_calculator_and_time_tools(client):
    result = client.post("/api/chat", json={"question": "帮我计算 250*3"}).json()
    assert result["engine"] == "local_demo"
    assert "750" in result["answer"]
    assert "calculator" in result["used_tools"]

    now = client.post("/api/chat", json={"question": "现在几点？"}).json()
    assert "get_current_time" in now["used_tools"]

    multi = client.post("/api/chat", json={
        "question": "报销交通费需要什么材料？", "mode": "multi"
    }).json()
    assert multi["agent"] in {"knowledge", "math", "general"}
    assert multi["route_source"] == "rules"
    assert multi["engine"] == "local_demo"


def test_retrieval_debug_and_upload_validation(client):
    debug = client.post("/api/retrieval/debug", json={"query": "年假"}).json()
    assert debug["vector"] and debug["keyword"] and debug["rrf"]
    assert debug["reranked"] and debug["parents"]
    assert {"rank", "score", "chunk_id", "content"} <= set(debug["reranked"][0])

    # top_k 限制精排数量；parent 分数应等于其命中 child 的最高精排分，不能全部同分
    limited = client.post("/api/retrieval/debug", json={"query": "年假", "top_k": 5}).json()
    assert len(limited["reranked"]) <= 5
    child_scores = {hit["chunk_id"]: hit["score"] for hit in limited["reranked"]}
    for parent in limited["parents"]:
        expected = max(child_scores[cid] for cid in parent["child_ids"] if cid in child_scores)
        assert abs(parent["score"] - expected) < 1e-6
    assert len({p["score"] for p in debug["parents"]}) >= 1  # 至少可由 child 分数复算

    bad = client.post("/api/documents/ingest", files={"file": ("evil.exe", b"hello")})
    assert bad.status_code == 400
    empty = client.post("/api/documents/ingest", files={"file": ("empty.txt", b"")})
    assert empty.status_code == 400


def test_upload_unique_document_is_searchable(client):
    content = "星云报销专用条款：火星出差补贴为每天 432 元，需提供宇宙通行发票。"
    response = client.post(
        "/api/documents/ingest",
        files={"file": ("星云条款.txt", content.encode("utf-8"), "text/plain")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["chunks"] > 0

    debug = client.post("/api/retrieval/debug", json={"query": "火星出差补贴"}).json()
    assert any("火星" in hit["content"] for hit in debug["reranked"])


def test_monitor_and_eval(client):
    before = client.get("/api/stats").json()["queries"]
    client.post("/api/chat", json={"question": "入职满一年有几天年假？"})
    overview = client.get("/api/monitor/overview").json()
    assert overview["queries"] >= before + 1
    assert overview["latency"]["count"] >= 1
    assert overview["recent"][0]["question"]
    assert "trace" in overview["recent"][0]

    evaluation = client.post("/api/eval/retrieval", json={"limit": 3}).json()
    assert evaluation["total"] == 3
    assert len(evaluation["items"]) == 3
    assert 0 <= evaluation["recall_at_1"] <= 1

    historical = client.get("/api/eval/historical").json()
    assert "retrieval" in historical and "end_to_end" in historical


def test_safe_calculator_rejects_code_execution():
    assert safe_calculate("2 + 3 * 4") == 14
    for expression in ["__import__('os').system('dir')", "open('x')", "().__class__", "a + 1", "2 ** 99999"]:
        try:
            safe_calculate(expression)
        except ValueError:
            pass
        else:
            raise AssertionError(f"危险表达式未被拒绝: {expression}")


def test_chinese_math_demo_and_stream(client):
    assert local_math_expression("帮我计算 250*3") == "250*3"
    assert local_math_expression("128加76再打九折是多少") == "(128+76)*0.9"
    assert local_math_expression("500ml啤酒有哪些") == ""

    response = client.post("/api/chat", json={"question": "128加76再打九折是多少"})
    body = response.json()
    assert "183.6" in body["answer"]
    assert "calculator" in body["used_tools"]

    with client.stream("POST", "/api/chat/stream", json={"question": "入职满一年有几天年假"}) as stream:
        text = "".join(stream.iter_text())
    assert '"event": "meta"' in text
    assert '"event": "token"' in text
    assert '"event": "done"' in text


def test_knowledge_tool_mutates_parent_context_sources(client):
    holder: list = []
    token = retrieval_sources_var.set(holder)
    try:
        result = search_knowledge_base.invoke({"query": "入职满三年有几天年假"})
    finally:
        retrieval_sources_var.reset(token)
    assert holder, "工具应原地更新父任务的 sources 容器"
    assert any("年假" in source["content"] for source in holder)
    assert "年假" in result


def test_sqlite_connection_is_closed_after_context():
    if backend_name() != "sqlite":
        return
    with _sqlite_conn() as conn:
        conn.execute("SELECT 1").fetchone()
    try:
        conn.execute("SELECT 1")
    except Exception:
        return
    raise AssertionError("SQLite 连接在退出上下文后仍未关闭")


def test_extractive_answer_does_not_use_number_only_evidence():
    parents = [{"content": "公司食堂提供午餐，午休时间为十二点至一点。", "chunk_id": 1}]
    answer, cited = local_extractive_answer("公司食堂几点开饭？", parents)
    assert answer.startswith("根据现有资料")
    assert cited == []


def test_trace_id_consistency(client):
    response = client.post("/api/chat", json={"question": "入职满一年有几天年假？"})
    trace_id = response.headers.get("x-trace-id")
    assert trace_id and trace_id != "-"
    latest = client.get("/api/monitor/logs?limit=1").json()["items"][0]
    assert latest["trace_id"] == trace_id


class _FakeResponse:
    def __init__(self, content, usage):
        self.content = content
        self.usage_metadata = usage


def test_llm_failure_logs_actual_reason(client, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("llm down")

    monkeypatch.setattr(agent_service, "get_agent_graph", boom)
    monkeypatch.setattr(settings, "llm_api_key", "sk-fake")
    result = asyncio.run(agent_service.run_agent("入职满一年有几天年假？", "fake-llm-thread"))
    assert result["engine"] == "local_demo"
    assert "LLM 调用失败" in result["fallback_reason"]
    latest = database.list_query_logs(1)[0]
    assert latest["thread_id"] == "fake-llm-thread"
    assert "LLM 调用失败" in latest["fallback_reason"]


def test_supervisor_route_failure_logs_route_source(client, monkeypatch):
    async def failed_route(question):
        return "knowledge", "rules_fallback", 0, 0

    monkeypatch.setattr(supervisor, "route_to_agent", failed_route)
    monkeypatch.setattr(settings, "llm_api_key", "sk-fake")
    result = asyncio.run(supervisor.run_multi_agent("报销交通费需要什么材料？", "fake-multi-route"))
    assert result["route_source"] == "rules_fallback"
    latest = database.list_query_logs(1)[0]
    assert latest["route_source"] == "rules_fallback"
    assert latest["thread_id"] == "fake-multi-route"


def test_new_turn_messages_only_current():
    messages = [
        HumanMessage(content="old"),
        AIMessage(content="old answer"),
        ToolMessage(content="old tool", tool_call_id="1", name="old_tool"),
        HumanMessage(content="new"),
        AIMessage(content="new answer", usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}),
        ToolMessage(content="new tool", tool_call_id="2", name="calculator"),
    ]
    current = _new_turn_messages(messages, "new")
    assert [m.content for m in current] == ["new answer", "new tool"]


def test_supervisor_route_returns_usage(monkeypatch):
    async def fake_invoke(messages):
        return _FakeResponse("math", {"input_tokens": 11, "output_tokens": 3})

    monkeypatch.setattr(supervisor, "llm_invoke", fake_invoke)
    monkeypatch.setattr(settings, "llm_api_key", "sk-fake")
    name, source, prompt_tokens, completion_tokens = asyncio.run(supervisor.route_to_agent("计算250*3"))
    assert (name, source, prompt_tokens, completion_tokens) == ("math", "llm", 11, 3)


def test_filter_sources_by_citations():
    sources = [{"index": 1, "chunk_id": 1}, {"index": 2, "chunk_id": 2}]
    selected, note = filter_sources_by_citations("答案依据 [2]", sources)
    assert [s["index"] for s in selected] == [2] and note is None

    selected, note = filter_sources_by_citations("没有引用编号", sources)
    assert selected == [] and "未标注" in note

    selected, note = filter_sources_by_citations("越界 [9]", sources)
    assert selected == [] and "越界" in note

    selected, note = filter_sources_by_citations("部分 [1][9]", sources)
    assert [s["index"] for s in selected] == [1] and "9" in note


def test_knowledge_tool_merges_sources_with_stable_indices(client):
    holder: list = []
    token = retrieval_sources_var.set(holder)
    try:
        search_knowledge_base.invoke({"query": "年假"})
        search_knowledge_base.invoke({"query": "报销交通费"})
    finally:
        retrieval_sources_var.reset(token)
    assert holder
    assert len({s["chunk_id"] for s in holder}) == len(holder)
    assert [s["index"] for s in holder] == list(range(1, len(holder) + 1))


def test_stream_rejects_multi_and_length_limit(client):
    response = client.post("/api/chat/stream", json={"question": "年假", "mode": "multi"})
    assert response.status_code == 400
    too_long = client.post("/api/chat", json={"question": "a" * 1001})
    assert too_long.status_code == 422
