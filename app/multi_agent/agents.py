"""多智能体：专业 Agent 工厂。

核心技巧是"闭包工厂"：
  三个专家的图结构完全一样（agent ↔ tools 的 ReAct 循环），
  区别只在两点——系统提示词不同、绑定的工具不同。
  如果复制三遍图代码，改一处要改三处；用一个工厂函数 + 闭包，
  把"不同的部分"当参数传进去，"相同的部分"只写一遍。

每个专家 = 一张编译好的 LangGraph 图，有自己的人设和工具集。
复用单 Agent 模块里的 tools_node（执行工具）和 should_continue（调度），
只重写"思考节点"，因为只有它需要注入各专家专属的提示词和工具。
"""

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import make_tools_node, should_continue
from app.agent.state import AgentState
from app.agent.tools import calculator, get_current_time, search_knowledge_base
from app.core.llm import llm_with_tools
from app.multi_agent.prompts import (
    GENERAL_AGENT_PROMPT,
    KNOWLEDGE_AGENT_PROMPT,
    MATH_AGENT_PROMPT,
)


def create_specialized_agent(system_prompt: str, tools: list):
    """创建一个专家图。

    Args:
        system_prompt: 该专家的人设/规则（来自 prompts.py）
        tools: 该专家被允许使用的工具列表（工具隔离的关键）

    Returns:
        编译好的 LangGraph 图，可直接 ainvoke / astream。
    """

    # ---- 用闭包定制"思考节点" ----
    # 这个内部函数能"记住"外层传进来的 system_prompt 和 tools，
    # 哪怕 create_specialized_agent 早已执行完毕。这就是闭包。
    async def specialized_agent_node(state: AgentState) -> dict:
        messages = state["messages"]

        # 首轮注入该专家专属的系统提示词（只插一次）
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=system_prompt)] + messages

        # 绑定的是"这个专家"的工具子集，模型看不到其他专家的工具
        response = await llm_with_tools(messages, tools)
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }
 
    # ---- 组装图（结构和单 Agent 完全一致，只是思考节点换成定制版）----
    graph = StateGraph(AgentState)
    graph.add_node("agent", specialized_agent_node)  # 定制思考节点
    # 复用执行节点工厂：专家只绑定自己职责内的工具
    graph.add_node("tools", make_tools_node({t.name: t for t in tools}))

    graph.add_edge(START, "agent")
    # should_continue 也是复用的：步数保险丝 + "要不要继续调工具"的判断通用
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )
    graph.add_edge("tools", "agent")                 # 工具结果回来再思考

    # 专家图不挂 checkpointer：一次会话的记忆在 Supervisor 层统一管理，
    # 专家只负责"接到一个问题、处理完返回"，保持无状态、简单。
    return graph.compile()


def get_specialized_agents() -> dict:
    """构造并返回全部专家：名字 -> 编译好的图。"""
    return {
        # 知识库专家：只给检索工具，它算不了数、也看不了时间
        "knowledge": create_specialized_agent(
            KNOWLEDGE_AGENT_PROMPT,
            [search_knowledge_base],
        ),
        # 计算专家：只给计算器
        "math": create_specialized_agent(
            MATH_AGENT_PROMPT,
            [calculator],
        ),
        # 通用专家：给时间工具（常识直接答，不需要工具）
        "general": create_specialized_agent(
            GENERAL_AGENT_PROMPT,
            [get_current_time],
        ),
    }
