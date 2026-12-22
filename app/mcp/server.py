"""内置 MCP Server：以 MCP 协议暴露确定性工具（独立 stdio 进程）。

启动方式（被 client 作为子进程拉起）：
    python -m app.mcp.server

面试要点：MCP Server 与主应用解耦，这里演示了"工具独立成服务"的能力；
calculate 复用主应用的 AST 白名单计算器，避免参考实现里 eval 的注入风险。
"""

from __future__ import annotations

from datetime import datetime

from mcp.server.fastmcp import FastMCP

from app.agent.tools import safe_calculate

mcp = FastMCP("EkaTools")


@mcp.tool()
def calculate(expression: str) -> str:
    """执行安全数学计算，支持 + - * / // % ** 与括号。

    Args:
        expression: 合法数学表达式，例如 "2 + 3 * 4"
    """
    try:
        value = safe_calculate(expression)
        return f"{expression} = {value}"
    except Exception as exc:  # noqa: BLE001 - 工具错误作为文本返回给模型
        return f"计算失败：{exc}"


@mcp.tool()
def current_time() -> str:
    """获取当前日期与时间（无参数）。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run() -> None:
    mcp.run()


if __name__ == "__main__":
    run()
