"""Redis 缓存层：检索结果缓存，Redis 不可用时透明降级为无缓存。

设计（可讲、可验证）：
- 惰性连接：首次使用时探测 Redis，失败后进程内标记 disabled，不再重复重试；
- 所有读写都在 try/except 内兜底，Redis 挂掉不影响主链路（降级为"每次都重新检索"）；
- key 带租户 + query 摘要 + top_k，避免跨租户串数据；
- 入库 / 重置演示库时按前缀清缓存，保证新文档立即可被检索到。

注意：redis 是同步客户端，只在 asyncio.to_thread 线程里被调用，不阻塞事件循环。
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

_client: Any | None = None
_available: bool | None = None  # None=未探测，True=可用，False=降级


def _redis() -> Any | None:
    global _client, _available
    if _available is not None:
        return _client if _available else None
    try:
        import redis

        client = redis.Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=1,
            socket_timeout=1,
            decode_responses=True,
        )
        client.ping()
        _client = client
        _available = True
        logger.info("Redis 缓存已连接")
    except Exception as exc:  # noqa: BLE001 - 缓存属于可降级能力
        logger.warning("Redis 不可用（%s），检索缓存降级为关闭", exc)
        _client = None
        _available = False
    return _client if _available else None


def cache_status() -> str:
    return "redis" if _redis() else "disabled"


def retrieval_cache_key(query: str, top_k: int, tenant_id: str) -> str:
    digest = hashlib.sha1(f"{tenant_id}:{query}:{top_k}".encode("utf-8")).hexdigest()
    return f"eka:retrieval:{digest}"


def cache_get(key: str) -> Any | None:
    client = _redis()
    if client is None:
        return None
    try:
        raw = client.get(key)
        return json.loads(raw) if raw else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis 读取失败: %s", exc)
        return None


def cache_set(key: str, value: Any, ttl: int | None = None) -> bool:
    client = _redis()
    if client is None:
        return False
    try:
        client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl if ttl is not None else settings.retrieval_cache_ttl)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis 写入失败: %s", exc)
        return False


def cache_delete_prefix(prefix: str) -> int:
    """按前缀删除（入库/重置后让缓存失效）；Redis 不可用时返回 0。"""
    client = _redis()
    if client is None:
        return 0
    try:
        count = 0
        for key in client.scan_iter(match=prefix + "*", count=100):
            client.delete(key)
            count += 1
        return count
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis 前缀清理失败: %s", exc)
        return 0


def invalidate_retrieval_cache(tenant_id: str = "default") -> int:
    # key 由 tenant+query 摘要生成，无法按明文 tenant 前缀删，直接清空全部检索缓存
    return cache_delete_prefix("eka:retrieval:")
