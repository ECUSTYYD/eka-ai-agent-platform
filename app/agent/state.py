"""Agent 状态定义（LangGraph 的核心）。

LangGraph 把一次 Agent 运行抽象成一张"图"：
  节点（node）= 一段处理逻辑（调 LLM、执行工具）
  边（edge）  = 节点之间的跳转规则
  状态（State）= 在所有节点之间流动、被不断更新的共享数据

State 就是这张图的"共享内存"。每个节点读它、返回对它的修改，
LangGraph 负责把修改按字段的 reducer 规则合并。
"""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Agent 的全局状态。

    字段分两类，区别全在有没有 reducer：
      - 带 reducer（messages）：节点返回的值"按规则合并"进旧值
      - 不带 reducer（step_count）：节点返回的值"直接覆盖"旧值
    """

    # 对话历史：人、AI、工具的所有消息按时间排列在这里
    # add_messages 是 reducer：新消息自动"追加"到历史末尾，而非覆盖
    messages: Annotated[list[BaseMessage], add_messages]

    # 已执行的步数：判断是否超过 max_agent_steps，防止死循环
    # 无 reducer -> 覆盖语义：返回几就变成几
    step_count: int
