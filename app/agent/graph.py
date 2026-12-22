"""Agent 图：StateGraph 编排 + AsyncSqliteSaver checkpoint + MCP 工具注入。"""

from contextlib import AsyncExitStack
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import make_agent_node, make_tools_node, should_continue
from app.agent.state import AgentState
from app.agent.tools import ALL_TOOLS, TOOL_MAP, extend_tools
from app.config import settings
from app.mcp.client import load_mcp_tools

# 进程级单例：图只构建一次；AsyncExitStack 负责在进程结束时关闭 sqlite 连接
_compiled_graph = None
_exit_stack = AsyncExitStack()


def build_graph(checkpointer=None, tools=None, tool_map=None):
    """声明节点、边，编译出一张可运行的图。

    checkpointer 传 None 也能跑（纯内存、不持久化）；
    传入 AsyncSqliteSaver 则每一步 State 都落 SQLite。
    tools/tool_map 可注入（内置工具 + MCP 工具合并后的集合）。
    """
    tools = tools or ALL_TOOLS
    tool_map = tool_map or TOOL_MAP
    agent_node = make_agent_node(tools)
    tools_node = make_tools_node(tool_map)

    graph = StateGraph(AgentState)

    # 1. 注册节点：名字 -> 节点函数，和 should_continue 返回的字符串保持一致
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    # 2. 入口边：图一启动先进 agent 思考工位
    graph.add_edge(START, "agent")

    # 3. 条件边：agent 之后去哪，由 should_continue 的返回值在映射表里查
    #    返回 "tools"  -> 去 tools 节点
    #    返回 "__end__" -> END（LangGraph 里 END 常量的值就是 "__end__"）
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )

    # 4. 工具执行完无条件回到 agent，形成 ReAct 闭环
    graph.add_edge("tools", "agent")

    # 5. 编译：把声明变成可执行对象。绑定 checkpointer 开启持久化
    return graph.compile(checkpointer=checkpointer)


async def get_agent_graph():
    """懒加载单例：首次调用时初始化 sqlite checkpointer、加载 MCP 工具并编译图。

    必须是 async：AsyncSqliteSaver 的建立需要 await。
    调用方写法：graph = await get_agent_graph()
    """
    global _compiled_graph
    if _compiled_graph is None:
        # checkpoint 数据库放在项目根的 data/ 下
        cp_dir = Path(__file__).resolve().parent.parent.parent / "data"
        cp_dir.mkdir(exist_ok=True)

        # enter_async_context：把 saver 的生命周期交给全局 exit_stack，
        # 进程结束统一关闭，避免 sqlite 连接泄漏
        saver = await _exit_stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(cp_dir / "checkpoints.db"))
        )
        # 加载 MCP 工具（失败自动降级为空列表），与内置工具合并后注入图
        mcp_tools = await load_mcp_tools()
        tools, tool_map = extend_tools(mcp_tools)
        _compiled_graph = build_graph(saver, tools, tool_map)
    return _compiled_graph
