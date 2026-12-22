"""MCP 与 Redis 专项回归：工具桥接、安全计算、缓存降级与工具合并去重。"""

from __future__ import annotations

import asyncio

import pytest

from app.agent.tools import ALL_TOOLS, extend_tools
from app.core import cache
from app.mcp.client import load_mcp_tools


def test_redis_cache_degrades_gracefully_without_redis():
    # 本机/CI 无 Redis：应透明降级，不抛异常
    assert cache.cache_status() == "disabled"
    assert cache.cache_get("eka:retrieval:whatever") is None
    assert cache.cache_set("eka:retrieval:whatever", {"a": 1}) is False
    assert cache.invalidate_retrieval_cache("default") == 0


def test_retrieval_cache_key_is_stable_and_scoped():
    a = cache.retrieval_cache_key("年假", 20, "acme")
    b = cache.retrieval_cache_key("年假", 20, "acme")
    c = cache.retrieval_cache_key("年假", 20, "globex")
    d = cache.retrieval_cache_key("年假", 10, "acme")
    assert a == b
    assert a != c and a != d
    assert a.startswith("eka:retrieval:")


def test_extend_tools_dedup_and_preserve_builtins():
    class _FakeTool:
        def __init__(self, name):
            self.name = name

    builtin_names = {t.name for t in ALL_TOOLS}
    duplicate_name = next(iter(builtin_names))
    tools, tool_map = extend_tools([_FakeTool("calculate"), _FakeTool(duplicate_name)])
    names = [t.name for t in tools]
    assert "calculate" in names
    assert len(names) == len(builtin_names) + 1  # 只新增 1 个，重名工具被去重
    assert set(tool_map) == set(names)


def test_mcp_tools_load_and_calculate_safely():
    tools = asyncio.run(load_mcp_tools())
    if not tools:
        pytest.skip("当前环境无法加载 MCP 工具，已按降级路径处理")
    by_name = {t.name: t for t in tools}
    assert "calculate" in by_name and "current_time" in by_name

    # MCP calculate 复用主应用 AST 白名单，危险表达式必须被拒绝
    result = asyncio.run(by_name["calculate"].ainvoke({"expression": "2 + 3 * 4"}))
    assert "14" in str(result)
    blocked = asyncio.run(by_name["calculate"].ainvoke({"expression": "__import__('os').system('dir')"}))
    assert "失败" in str(blocked) or "错误" in str(blocked)
