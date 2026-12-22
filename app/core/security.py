"""企业安全基础设施：API Key 鉴权、RBAC、租户解析、配置校验与进程内限流。

设计目标（可验证、不过度承诺）：
- API Key 只从环境变量/密钥管理注入，代码与仓库中不保存任何真实密钥；
- 比较使用 hmac.compare_digest，避免简单字符串比较的时序泄露；
- 角色最小权限：admin 可写库/评测/监控/审计，user 只能问答与只读检索；
- 限流为单进程滑动窗口，多副本部署需替换为 Redis 等集中式实现。
"""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from fastapi import HTTPException, Request

from app.config import Settings, settings

ROLES = {"admin", "user"}
_TENANT_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
_NAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,32}$")
_KEY_MIN_LEN = 8


@dataclass(frozen=True)
class Identity:
    tenant_id: str
    role: str
    actor: str
    auth_mode: str  # api_key | open


def parse_api_keys(raw: str) -> dict[str, Identity]:
    """解析 API_KEYS：每条形如 key:tenant:role[:name]，分隔符为逗号/分号/换行。"""
    entries = [item.strip() for item in re.split(r"[,;\n]+", raw or "") if item.strip()]
    parsed: dict[str, Identity] = {}
    for entry in entries:
        parts = entry.split(":")
        if len(parts) not in {3, 4}:
            raise ValueError("API_KEYS 条目格式应为 key:tenant:role[:name]")
        key, tenant, role = parts[0].strip(), parts[1].strip(), parts[2].strip().lower()
        name = parts[3].strip() if len(parts) == 4 else ""
        if len(key) < _KEY_MIN_LEN:
            raise ValueError(f"API Key 长度至少 {_KEY_MIN_LEN} 位")
        if not _TENANT_RE.match(tenant):
            raise ValueError("API_KEYS 中 tenant 只允许字母、数字、下划线和连字符（1-32 位）")
        if role not in ROLES:
            raise ValueError("API_KEYS 中 role 只能是 admin 或 user")
        if name and not _NAME_RE.match(name):
            raise ValueError("API_KEYS 中 name 只允许字母、数字、点、下划线和连字符（1-32 位）")
        if key in parsed:
            raise ValueError("API_KEYS 中存在重复的 Key")
        parsed[key] = Identity(
            tenant_id=tenant,
            role=role,
            actor=name or f"{tenant}:{role}",
            auth_mode="api_key",
        )
    return parsed


def validate_runtime_config(cfg: Settings | None = None) -> None:
    """启动即校验：配置错误直接失败，不带着默认/弱配置进入生产。"""
    cfg = cfg or settings
    mode = (cfg.auth_mode or "auto").strip().lower()
    if mode not in {"auto", "api_key", "open"}:
        raise RuntimeError("AUTH_MODE 只能是 auto/api_key/open")
    if cfg.is_production and mode == "open":
        raise RuntimeError("生产环境禁止 AUTH_MODE=open")
    if cfg.rate_limit_per_minute < 0:
        raise RuntimeError("RATE_LIMIT_PER_MINUTE 不能为负数")
    if cfg.max_request_bytes < 1024:
        raise RuntimeError("MAX_REQUEST_BYTES 过小（至少 1024 字节）")

    keys = parse_api_keys(cfg.api_keys)
    if mode == "api_key" and not keys:
        raise RuntimeError("AUTH_MODE=api_key 时必须配置 API_KEYS")

    if cfg.is_production:
        if not keys:
            raise RuntimeError("生产环境必须配置 API_KEYS（格式 key:tenant:role[:name]）")
        if not cfg.llm_configured:
            raise RuntimeError("生产环境必须配置真实的 LLM_API_KEY")
        if (cfg.app_db_backend or "").lower() != "postgres":
            raise RuntimeError("生产环境必须使用 APP_DB_BACKEND=postgres")
        if cfg.auto_seed_demo:
            raise RuntimeError("生产环境禁止 AUTO_SEED_DEMO=true（演示数据不应写入生产库）")
        if "*" in cfg.cors_origin_list:
            raise RuntimeError("生产环境 CORS_ORIGINS 禁止使用通配符 *")


def normalize_tenant(raw: str | None) -> str:
    value = (raw or "").strip()
    if not value:
        return "default"
    if not _TENANT_RE.match(value):
        raise ValueError("X-Tenant-Id 只允许字母、数字、下划线和连字符（1-32 位）")
    return value


def resolve_identity(
    api_key: str | None,
    header_tenant: str | None = None,
) -> Identity | None:
    """按当前配置解析身份；鉴权开启且 Key 无效时返回 None。"""
    if settings.auth_required:
        candidate = (api_key or "").strip()
        if not candidate:
            return None
        matched: Identity | None = None
        for stored_key, identity in parse_api_keys(settings.api_keys).items():
            if hmac.compare_digest(candidate.encode("utf-8"), stored_key.encode("utf-8")):
                matched = identity
        return matched
    return Identity(
        tenant_id=normalize_tenant(header_tenant),
        role="admin",
        actor="demo-open",
        auth_mode="open",
    )


def is_public_api_path(path: str) -> bool:
    return path in {
        "/api/health",
        "/api/health/live",
        "/api/health/ready",
        "/api/auth/me",
    }


def get_request_identity(request: Request) -> Identity | None:
    return getattr(request.state, "identity", None)


def require_roles(*allowed: str):
    """FastAPI 依赖：要求当前请求身份属于指定角色。"""

    async def dependency(request: Request) -> Identity:
        identity = get_request_identity(request)
        if identity is None:
            raise HTTPException(status_code=401, detail="缺少或无效的 API Key")
        if identity.role not in allowed:
            raise HTTPException(status_code=403, detail="权限不足：当前角色无权执行该操作")
        return identity

    return dependency


class RateLimiter:
    """进程内滑动窗口限流：per identity/key + 60 秒窗口。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, bucket: str, limit: int, now: float | None = None) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic() if now is None else now
        window_start = now - 60.0
        with self._lock:
            hits = self._hits[bucket]
            while hits and hits[0] <= window_start:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(1, int(60 - (now - hits[0])) + 1)
                return False, retry_after
            hits.append(now)
            # 防止长期运行时字典无限增长
            if len(self._hits) > 10000:
                for key in [k for k, v in self._hits.items() if not v]:
                    self._hits.pop(key, None)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = RateLimiter()


def rate_limit_bucket(identity: Identity | None, api_key: str | None, client_ip: str) -> str:
    if identity is not None and identity.auth_mode == "api_key" and api_key:
        digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
        return f"key:{digest}"
    return f"ip:{client_ip or 'unknown'}"
