"""API 路由：健康探针、身份、文档、检索调试、对话、监控、审计与评测。

所有业务接口都按当前请求身份（API Key → tenant + role）做租户隔离与 RBAC：
- user：问答、检索调试、文档列表、统计、历史评测参考
- admin：额外允许上传入库、重置演示库、运行评测、查看监控与审计日志
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.agent.service import run_agent, run_agent_stream
from app.api.schemas import ChatRequest, ChatResponse, EvalRequest, RetrievalDebugRequest
from app.config import settings
from app.core.context import current_client_ip, current_tenant_id
from app.core.logger import logger, trace_id_var
from app.core.metrics import metrics
from app.core.security import Identity, get_request_identity, require_roles
from app.db import database
from app.multi_agent.supervisor import run_multi_agent
from app.rag.embedding import embedding_provider
from app.rag.retriever import debug_search
from app.rag.service import ingest_document, seed_demo_handbook
from app.services.evaluation import historical_results, run_retrieval_eval

router = APIRouter()
ALLOWED_SUFFIXES = {".txt", ".md", ".pdf", ".docx", ".html", ".htm"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

admin_only = require_roles("admin")
member_only = require_roles("admin", "user")


def _stats(tenant_id: str | None = None) -> dict:
    return {
        **database.counts(tenant_id or current_tenant_id()),
        "backend": database.backend_name(),
        "embedding_provider": embedding_provider(),
    }


def _audit(
    identity: Identity | None,
    action: str,
    resource: str = "",
    status: str = "ok",
    detail: dict | None = None,
) -> None:
    """写审计日志；失败只告警不影响主业务。"""
    tenant = identity.tenant_id if identity else current_tenant_id()
    actor = identity.actor if identity else "anonymous"
    try:
        database.insert_audit_log(
            tenant_id=tenant,
            actor=actor,
            action=action,
            resource=resource,
            status=status,
            trace_id=trace_id_var.get(),
            ip=current_client_ip(),
            detail=detail or {},
        )
    except Exception as exc:
        logger.warning("审计日志写入失败: %s", exc)


@router.get("/health")
async def health(request: Request) -> dict:
    identity = get_request_identity(request)
    base = {
        "status": "ok",
        "timestamp": time.time(),
        "backend": database.backend_name(),
        "embedding_provider": embedding_provider(),
        "llm_configured": settings.llm_configured,
        "engine": "llm" if settings.llm_configured else "local_demo",
        "auth_required": settings.auth_required,
    }
    if identity is None:
        # 鉴权开启且未带有效 Key：只返回公开运行态，不泄露任何租户计数
        return {**base, "authenticated": False}
    counts = await asyncio.to_thread(database.counts, identity.tenant_id)
    return {
        **base,
        "authenticated": True,
        "tenant_id": identity.tenant_id,
        "role": identity.role,
        **counts,
    }


@router.get("/health/live")
async def health_live() -> dict:
    """存活探针：进程能响应即 200，不依赖数据库。"""
    return {"status": "alive", "timestamp": time.time()}


@router.get("/health/ready")
async def health_ready():
    """就绪探针：数据库可用返回 200，否则 503。"""
    try:
        ready = await asyncio.to_thread(database.ping)
    except Exception as exc:
        logger.warning("就绪探针失败: %s", exc)
        ready = False
    if not ready:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "backend": database.backend_name()},
        )
    return {
        "status": "ready",
        "backend": database.backend_name(),
        "timestamp": time.time(),
    }


@router.get("/auth/me")
async def auth_me(request: Request) -> dict:
    """前端用于判断当前鉴权模式与身份；不返回 Key 本身。"""
    identity = get_request_identity(request)
    if not settings.auth_required:
        return {
            "authenticated": True,
            "auth_required": False,
            "auth_mode": "open",
            "tenant_id": identity.tenant_id if identity else current_tenant_id(),
            "role": identity.role if identity else "admin",
            "actor": identity.actor if identity else "demo-open",
        }
    if identity is not None and identity.auth_mode == "api_key":
        return {
            "authenticated": True,
            "auth_required": True,
            "auth_mode": "api_key",
            "tenant_id": identity.tenant_id,
            "role": identity.role,
            "actor": identity.actor,
        }
    has_key = bool((request.headers.get("x-api-key") or "").strip())
    return {
        "authenticated": False,
        "auth_required": True,
        "auth_mode": "api_key",
        "reason": "invalid" if has_key else "missing",
    }


@router.post("/documents/ingest")
async def ingest_doc(
    request: Request,
    file: UploadFile = File(...),
    identity: Identity = Depends(admin_only),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 txt/md/pdf/docx/html 文档")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="文件不能超过 5MB")
    if not content:
        raise HTTPException(status_code=400, detail="文件为空")

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        result = await asyncio.to_thread(
            ingest_document,
            tmp_path,
            file.filename,
            file.filename,
            identity.tenant_id,
        )
        metrics.inc("eka_ingest_requests_total", status="ok")
        _audit(identity, "document.ingest", file.filename or "", "ok", {"doc_id": result.get("doc_id")})
        return result
    except ValueError as exc:
        metrics.inc("eka_ingest_requests_total", status="error")
        _audit(identity, "document.ingest", file.filename or "", "error", {"error": "invalid_document"})
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        metrics.inc("eka_ingest_requests_total", status="error")
        logger.error("文档入库失败", error_type=type(exc).__name__)
        _audit(identity, "document.ingest", file.filename or "", "error", {"error_type": type(exc).__name__})
        raise HTTPException(status_code=500, detail="入库失败，请稍后重试") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.get("/documents")
async def documents(identity: Identity = Depends(member_only)) -> dict:
    items = await asyncio.to_thread(database.list_documents, identity.tenant_id)
    return {"items": items, "total": len(items)}


@router.post("/demo/reset")
async def reset_demo(identity: Identity = Depends(admin_only)) -> dict:
    if database.backend_name() != "sqlite":
        raise HTTPException(status_code=400, detail="只有 SQLite 演示模式可以重置")
    result = await asyncio.to_thread(seed_demo_handbook, True, identity.tenant_id)
    _audit(identity, "demo.reset", "sqlite-demo", "ok")
    return {"ok": True, **database.counts(identity.tenant_id), "doc_id": result["doc_id"]}


@router.post("/retrieval/debug")
async def retrieval_debug(
    req: RetrievalDebugRequest,
    identity: Identity = Depends(member_only),
) -> dict:
    return await asyncio.to_thread(debug_search, req.query, req.top_k, identity.tenant_id)


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, identity: Identity = Depends(member_only)) -> ChatResponse:
    if req.mode == "multi":
        result = await run_multi_agent(req.question, req.thread_id, identity.tenant_id)
    else:
        result = await run_agent(req.question, req.thread_id, identity.tenant_id)
    metrics.inc("eka_chat_requests_total", engine=result.get("engine", "unknown"), mode=req.mode)
    return ChatResponse(**result)


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, identity: Identity = Depends(member_only)):
    if req.mode != "single":
        raise HTTPException(status_code=400, detail="流式接口仅支持 single 模式；multi 请使用 /api/chat")

    async def event_generator():
        engine = "unknown"
        async for event in run_agent_stream(req.question, req.thread_id, identity.tenant_id):
            if event.get("event") == "done":
                engine = str(event.get("engine") or "unknown")
                metrics.inc("eka_chat_requests_total", engine=engine, mode=req.mode)
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@router.get("/stats")
async def stats(identity: Identity = Depends(member_only)) -> dict:
    # 兼容旧契约：仅三个整数计数；后端信息看 /api/health 或 /api/monitor/overview
    return await asyncio.to_thread(database.counts, identity.tenant_id)


def _percentile(values: list[int], p: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    idx = min(len(values) - 1, round((len(values) - 1) * p))
    return values[idx]


@router.get("/monitor/overview")
async def monitor_overview(identity: Identity = Depends(admin_only)) -> dict:
    tenant_id = identity.tenant_id

    def _build() -> dict:
        recent = database.list_query_logs(20, tenant_id)
        # 延迟和 token 统计取最近 100 条，避免为演示做全表扫描
        logs = database.list_query_logs(100, tenant_id)
        latencies = [int(x.get("latency_ms") or 0) for x in logs]
        engines: dict[str, int] = {}
        for log in logs:
            engine = log.get("engine") or "unknown"
            engines[engine] = engines.get(engine, 0) + 1
        return {
            **_stats(tenant_id),
            "latency": {
                "count": len(latencies),
                "avg": round(sum(latencies) / len(latencies), 1) if latencies else 0,
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
                "max": max(latencies) if latencies else 0,
            },
            "prompt_tokens": sum(int(x.get("prompt_tokens") or 0) for x in logs),
            "completion_tokens": sum(int(x.get("completion_tokens") or 0) for x in logs),
            "total_tokens": sum(
                int(x.get("prompt_tokens") or 0) + int(x.get("completion_tokens") or 0)
                for x in logs
            ),
            "engine_counts": engines,
            "recent": recent,
        }

    return await asyncio.to_thread(_build)


@router.get("/monitor/logs")
async def monitor_logs(limit: int = 20, identity: Identity = Depends(admin_only)) -> dict:
    return {"items": await asyncio.to_thread(database.list_query_logs, limit, identity.tenant_id)}


@router.get("/monitor/audit")
async def monitor_audit(limit: int = 20, identity: Identity = Depends(admin_only)) -> dict:
    items = await asyncio.to_thread(database.list_audit_logs, limit, identity.tenant_id)
    return {"items": items, "total": len(items)}


@router.get("/eval/historical")
async def eval_historical(identity: Identity = Depends(member_only)) -> dict:
    return historical_results()


@router.post("/eval/retrieval")
async def eval_retrieval(
    req: EvalRequest,
    identity: Identity = Depends(admin_only),
) -> dict:
    result = await asyncio.to_thread(run_retrieval_eval, req.limit, identity.tenant_id)
    metrics.inc("eka_eval_requests_total", status="ok")
    _audit(identity, "eval.retrieval", f"limit={req.limit}", "ok", {"total": result.get("total")})
    return result
