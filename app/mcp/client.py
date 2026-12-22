"""MCP 客户端：连接内置 MCP Server，把 MCP 工具桥接成 LangChain Tool。

- 使用 langchain-mcp-adapters 的 MultiServerMCPClient 走 stdio 传输；
- 加载失败（server 缺失 / 依赖不可用）时降级为仅内置工具，不阻塞应用启动；
- 工具加载后由 adapters 在每次调用时自动建立新 session，无需手动维护连接。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 名称 → stdio 启动命令（用 sys.executable 确保子进程复用当前 venv 的解释器）
MCP_SERVERS: dict[str, dict] = {
    "eka_tools": {
        "command": sys.executable,
        "args": ["-m", "app.mcp.server"],
        "transport": "stdio",
        "cwd": str(_PROJECT_ROOT),
    }
}

_mcp_tools: list = []
_loaded = False


async def load_mcp_tools() -> list:
    """加载 MCP 工具（幂等，进程内只加载一次）。"""
    global _mcp_tools, _loaded
    if _loaded:
        return _mcp_tools
    _loaded = True
    if not settings.mcp_enabled:
        logger.info("MCP 已禁用，仅使用内置工具")
        return []

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        client = MultiServerMCPClient(MCP_SERVERS)
        tools = await client.get_tools()
        _mcp_tools = list(tools)
        logger.info("MCP 工具加载完成", count=len(_mcp_tools), tools=[t.name for t in _mcp_tools])
    except Exception as exc:  # noqa: BLE001 - MCP 属于可降级能力
        logger.warning("MCP 工具加载失败，降级为仅内置工具: %s", exc)
        _mcp_tools = []
    return _mcp_tools


def loaded_mcp_tools() -> list:
    return _mcp_tools
