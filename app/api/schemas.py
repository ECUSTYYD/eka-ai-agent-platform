"""API 数据契约：请求校验与响应结构。"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="用户的问题")
    thread_id: str | None = Field(default=None, max_length=100, description="会话ID")
    mode: Literal["single", "multi"] = Field(default="single")


class SourceItem(BaseModel):
    index: int
    chunk_id: int
    document_id: int
    title: str = ""
    content: str = ""
    score: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    thread_id: str
    steps: int = 0
    used_tools: list[str] = Field(default_factory=list)
    agent: str | None = None
    engine: Literal["llm", "local_demo"] = "llm"
    route_source: str | None = None
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    sources: list[SourceItem] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    fallback_reason: str | None = None
    citation_note: str | None = None


class IngestResponse(BaseModel):
    doc_id: int
    filename: str
    chunks: int = 0
    duplicated: bool = False


class StatsResponse(BaseModel):
    documents: int
    chunks: int
    queries: int


class RetrievalDebugRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class EvalRequest(BaseModel):
    limit: int = Field(default=10, ge=1, le=41)
