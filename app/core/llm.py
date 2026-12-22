"""LLM 客户端统一封装。

为什么不直接到处 new ChatOpenAI？
1. 换模型/换供应商只改这一处（DeepSeek 走的是 OpenAI 兼容协议）
2. 超时、重试等容错策略全局统一
3. LLM 调用延迟 1~10 秒，必须 async，否则会堵死 FastAPI 事件循环
"""

from collections.abc import AsyncIterator

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from app.config import settings

def get_llm() -> ChatOpenAI:
    """创建一个 LLM 客户端实例。"""
    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=30,          # 单次请求 30 秒不返回就抛超时，避免请求挂死
        max_retries=2,       # SDK 内置重试（针对 429 限流/5xx）
    )

@retry(
    stop=stop_after_attempt(3),                          # 最多尝试 3 次
    wait=wait_exponential(multiplier=1, min=1, max=10),  # 间隔 1s -> 2s -> 最多 10s
    retry=retry_if_exception_type(Exception),            # 任何异常都重试（教学简化）
    reraise=True,                                        # 3 次都失败：抛出真实异常
)
async def llm_invoke(messages: list[BaseMessage]) -> BaseMessage:
    """普通调用：给消息列表，拿回完整回复。"""
    llm = get_llm()
    return await llm.ainvoke(messages)

async def llm_stream(messages: list[BaseMessage]) -> AsyncIterator[str]:
    """流式调用：逐个 token 产出文本（第 6 阶段 SSE 接口用）。"""
    llm = get_llm()
    async for chunk in llm.astream(messages):
        if chunk.content:          # 工具调用相关的 chunk 内容可能为空，跳过
            yield chunk.content

async def llm_with_tools(
    messages: list[BaseMessage],
    tools: list,
) -> BaseMessage:
    """绑定工具后调用：返回的消息里可能带 tool_calls（Agent 的核心，第 5 阶段用）。"""
    llm = get_llm().bind_tools(tools)
    return await llm.ainvoke(messages)