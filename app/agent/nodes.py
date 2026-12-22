"""LangGraph 节点：ReAct 循环的三个"工位"。

节点（node）就是图里的一个函数：接收当前 State，返回对 State 的"更新字典"。
本文件实现经典 ReAct（Reasoning + Acting）循环的三个工位：

  agent_node      思考：调 LLM，决定"直接回答"还是"调用工具"
  tools_node      行动：真正执行模型点名的工具，把结果喂回去
  should_continue 调度：条件边函数，决定下一步去 tools 还是结束

一次典型流转：
  START → agent ──(要工具)──→ tools ──→ agent ──(不要工具)──→ END
                 ↑___________________________________|
                 （工具结果回来后再思考，可能多轮）
"""

import time

from langchain_core.messages import SystemMessage, ToolMessage

from app.agent.state import AgentState
from app.agent.trace import record
from app.config import settings
from app.core.llm import llm_with_tools
from app.core.logger import logger

# Agent 的人设与规则。注意：工具清单要和 tools.py 里真实存在的工具保持一致，
# 否则模型可能去请求一个你根本没注册的工具，执行时只能报"未知工具"。
SYSTEM_PROMPT = """你是一个企业助手，可以通过调用工具来准确回答用户问题。

规则：
1. 先判断问题是否需要工具：内部制度问知识库，数值计算用计算器，时间类问题查时间。
2. 需要工具时，选择最合适的一个并给出正确参数；可以连续调用多个工具。
3. 拿到工具结果后再综合判断，信息足够就给出最终回答。
4. 只能基于工具返回的事实回答，不要编造；知识库没有就明确说明。
5. 最终用简洁中文回答。"""


async def make_agent_node(tools: list):
    """工厂：创建绑定指定工具集的思考节点（单 Agent 与多智能体共用）。"""
    async def agent_node(state: AgentState) -> dict:
        messages = state["messages"]

        # 首轮对话（消息里还没有 SystemMessage）时，把系统人设插到最前面
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        # 绑定工具集后请求模型；模型据此自主决定是否调用工具
        started = time.perf_counter()
        response = await llm_with_tools(messages, tools)
        record({
            "type": "llm",
            "name": "agent",
            "step": state.get("step_count", 0) + 1,
            "status": "ok",
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "summary": f"决定调用 {len(response.tool_calls)} 个工具" if response.tool_calls else "生成最终回答",
        })

        logger.info(
            "agent 思考完成",
            tool_calls=[tc["name"] for tc in response.tool_calls],
        )

        # messages 走 add_messages（追加）；step_count 无 reducer（覆盖为新值）
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }

    return agent_node


def make_tools_node(tool_map: dict):
    """工厂：创建执行节点，绑定工具名 → 工具对象的映射（MCP/专家工具可注入）。

    执行节点为 async：MCP 桥接工具是 StructuredTool，只能走 ainvoke；
    内置 @tool 的同步函数会由 LangChain 在线程池中执行，同样兼容 ainvoke。
    """

    async def tools_node(state: AgentState) -> dict:
        """行动工位：执行最后一条 AI 消息里请求的全部工具调用。

        模型一次可能请求多个工具（tool_calls 是列表），这里逐个执行，
        每个结果包成一条 ToolMessage，最后一并追加回 State。
        """
        last_ai_message = state["messages"][-1]

        tool_messages: list[ToolMessage] = []
        for call in last_ai_message.tool_calls:
            tool_name = call["name"]          # 模型点名的工具（字符串）
            tool_args = call["args"]          # 模型填好的参数（字典）
            call_id = call["id"]              # 本次调用的唯一 id（多工具时用于对应）

            tool = tool_map.get(tool_name)
            started = time.perf_counter()
            if tool is None:
                # 模型请求了未注册的工具：不抛异常，把错误作为结果返回，让模型自己改
                result = f"错误：工具 {tool_name} 不存在"
                ok = False
            else:
                try:
                    logger.info("执行工具", tool=tool_name, args=tool_args)
                    result = await tool.ainvoke(tool_args)  # MCP/内置工具统一走异步入口
                    ok = True
                except Exception as e:
                    # 工具异常兜底：错误也是一种"观察结果"，模型可据此换参数或换策略
                    result = f"工具执行出错：{e}"
                    ok = False

            record({
                "type": "tool",
                "name": tool_name,
                "step": state.get("step_count", 0),
                "status": "ok" if ok else "error",
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "args": tool_args,
                "summary": str(result)[:240],
            })

            tool_messages.append(ToolMessage(
                content=str(result),
                tool_call_id=call_id,
                name=tool_name,
            ))

        logger.info("工具执行完成", count=len(tool_messages))
        return {"messages": tool_messages}

    return tools_node


def should_continue(state: AgentState) -> str:
    """条件边调度函数：读取 State，返回下一节点的"名字"。

    返回 "tools"：最后一条 AI 消息请求了工具，且未超步数 → 去执行工具
    返回 END    ：无需工具，或已达到最大步数 → 结束
    """
    last_message = state["messages"][-1]
    steps = state.get("step_count", 0)
    # 保险丝：超过最大步数强制结束，防止模型反复调工具导致死循环、成本失控
    if steps >= settings.max_agent_steps:
        logger.warning("达到最大步数，强制结束", steps=steps)
        return "__end__"

    # 模型还想调工具 → 继续 ReAct 循环
    if getattr(last_message, "tool_calls", None):
        return "tools"

    # 模型给出的是纯文字最终答案 → 收尾
    return "__end__"
