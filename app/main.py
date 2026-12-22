"""FastAPI 应用入口。

启动：uvicorn app.main:app --reload --port 8000
文档：启动后访问 http://127.0.0.1:8000/docs

本文件负责：
  1. 创建 FastAPI 应用、挂路由、CORS 白名单、安全响应头
  2. lifespan：校验配置、初始化日志与数据库、关闭时清理
  3. 请求中间件：trace_id、API Key 鉴权、租户上下文、限流、访问日志、Prometheus 指标、错误脱敏
"""

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import settings
from app.core.context import actor_var, client_ip_var, role_var, tenant_id_var
from app.core.logger import logger, setup_logging, trace_id_var
from app.core.metrics import metrics
from app.core.security import (
    is_public_api_path,
    rate_limit_bucket,
    rate_limiter,
    resolve_identity,
    validate_runtime_config,
)
from app.db.database import backend_name, close_pool, counts, init_pool
from app.rag.embedding import embedding_provider
from app.rag.service import ensure_embedding_compatibility, seed_demo_handbook


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：yield 之前是启动，yield 之后是关闭。"""
    # ---- 启动 ----
    validate_runtime_config()
    setup_logging(settings.log_level)
    init_pool()
    # 首次使用 SQLite 时自动准备演示手册；PostgreSQL 不自动写业务数据
    if backend_name() == "sqlite" and settings.auto_seed_demo and counts()["documents"] == 0:
        result = seed_demo_handbook()
        logger.info("演示手册已初始化", documents=result["documents"], chunks=result["chunks"])
    else:
        reembedded = ensure_embedding_compatibility()
        if reembedded:
            logger.info("已按当前 Embedding 重建向量", count=reembedded)
    logger.info(
        "应用启动",
        env=settings.app_env,
        backend=backend_name(),
        auth_required=settings.auth_required,
        auth_mode=settings.auth_mode,
    )
    yield
    # ---- 关闭 ----
    close_pool()
    logger.info("应用已关闭")


app = FastAPI(
    title="Eka AI Agent Platform",
    description="RAG 知识库问答 + ReAct Agent 的多租户后端服务",
    version="2.1.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url=None,
    openapi_url="/openapi.json" if settings.enable_docs else None,
)


def _json_error(status_code: int, detail: str, trace_id: str, headers: dict | None = None) -> JSONResponse:
    response = JSONResponse(status_code=status_code, content={"detail": detail, "trace_id": trace_id})
    response.headers["X-Trace-Id"] = trace_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    for key, value in (headers or {}).items():
        response.headers[key] = value
    return response


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """给每个请求注入 trace_id / 租户身份，并统一处理鉴权、限流、审计、指标与错误脱敏。"""
    trace_id = str(uuid.uuid4())[:8]
    token = trace_id_var.set(trace_id)
    started = time.perf_counter()
    path = request.url.path
    method = request.method
    client_ip = request.client.host if request.client else "unknown"
    ip_token = client_ip_var.set(client_ip)
    tenant_token = role_token = actor_token = None
    status_code = 500

    try:
        # 1) 请求体大小上限（防止超大 body 拖垮进程；上传业务限制更严格为 5MB）
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > settings.max_request_bytes:
            metrics.inc("eka_request_rejected_total", reason="body_too_large")
            status_code = 413
            return _json_error(413, "请求体过大", trace_id)

        if path.startswith("/api/"):
            api_key = request.headers.get("x-api-key")
            auth_required = settings.auth_required
            identity = None

            if auth_required and not is_public_api_path(path):
                identity = resolve_identity(api_key)
                if identity is None:
                    reason = "missing" if not api_key else "invalid"
                    try:
                        await _write_auth_audit(method, path, trace_id, client_ip, reason)
                    except Exception as exc:  # 审计失败不能影响主流程响应
                        logger.warning("鉴权失败审计写入异常: %s", exc)
                    metrics.inc("eka_auth_failures_total", reason=reason)
                    status_code = 401
                    return _json_error(
                        401,
                        "缺少或无效的 API Key",
                        trace_id,
                        headers={"WWW-Authenticate": "X-API-Key"},
                    )
            else:
                try:
                    identity = resolve_identity(
                        api_key,
                        None if auth_required else request.headers.get("x-tenant-id"),
                    )
                except ValueError as exc:
                    status_code = 400
                    return _json_error(400, str(exc), trace_id)

            bucket = rate_limit_bucket(identity, api_key, client_ip)
            allowed, retry_after = await _check_rate_limit(bucket)
            if not allowed:
                metrics.inc("eka_rate_limited_total", path=path)
                status_code = 429
                return _json_error(
                    429,
                    "请求过于频繁，请稍后重试",
                    trace_id,
                    headers={"Retry-After": str(retry_after)},
                )

            request.state.identity = identity
            if identity is not None:
                tenant_token = tenant_id_var.set(identity.tenant_id)
                role_token = role_var.set(identity.role)
                actor_token = actor_var.set(identity.actor)

        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Trace-Id"] = trace_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
    except Exception as exc:  # 未捕获异常统一脱敏，真实堆栈只进日志
        logger.exception(
            "http 请求异常",
            method=method,
            path=path,
            error_type=type(exc).__name__,
        )
        status_code = 500
        return _json_error(500, "服务内部错误，请稍后重试", trace_id)
    finally:
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        route_path = getattr(route, "path", None) or ("<unmatched>" if status_code == 404 else path)
        metrics.observe_http(method, route_path, status_code, elapsed)
        logger.info(
            "http 请求",
            method=method,
            path=path,
            status=status_code,
            latency_ms=int(elapsed * 1000),
        )
        if tenant_token is not None:
            tenant_id_var.reset(tenant_token)
        if role_token is not None:
            role_var.reset(role_token)
        if actor_token is not None:
            actor_var.reset(actor_token)
        client_ip_var.reset(ip_token)
        trace_id_var.reset(token)


async def _write_auth_audit(method: str, path: str, trace_id: str, client_ip: str, reason: str) -> None:
    import asyncio

    from app.db import database

    await asyncio.to_thread(
        database.insert_audit_log,
        tenant_id="_system",
        actor="anonymous",
        action="auth.failed",
        resource=f"{method} {path}",
        status="denied",
        trace_id=trace_id,
        ip=client_ip,
        detail={"reason": reason},
    )


async def _check_rate_limit(bucket: str) -> tuple[bool, int]:
    import asyncio

    return await asyncio.to_thread(rate_limiter.check, bucket, settings.rate_limit_per_minute)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """兜底异常处理：不向客户端暴露堆栈或内部异常信息。"""
    logger.exception("未处理异常", path=request.url.path, error_type=type(exc).__name__)
    return _json_error(500, "服务内部错误，请稍后重试", trace_id_var.get())


# 挂载业务路由，统一加 /api 前缀
app.include_router(router, prefix="/api")

# 内置控制台：无 Node 构建、无外部 CDN
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics():
    body = metrics.render(
        {
            "version": app.version,
            "env": settings.app_env,
            "backend": backend_name(),
            "embedding_provider": embedding_provider(),
        }
    )
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/", include_in_schema=False)
async def root(request: Request):
    index = STATIC_DIR / "index.html"
    # 浏览器导航返回控制台；脚本/TestClient 等 JSON 客户端保留旧版根路径信息
    accepts_html = "text/html" in request.headers.get("accept", "")
    if index.exists() and accepts_html:
        return FileResponse(index)
    return {"name": "Eka AI Agent Platform", "version": app.version, "docs": "/docs"}


# CORS 改为配置白名单：留空则仅同源；生产禁止 "*"。
# 最后添加使其成为最外层中间件，确保鉴权/限流错误响应也带 CORS 头。
_cors_origins = settings.cors_origin_list
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Trace-Id", "X-Tenant-Id"],
        expose_headers=["X-Trace-Id"],
    )
