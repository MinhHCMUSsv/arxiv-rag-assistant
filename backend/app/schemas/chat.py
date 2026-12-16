"""Chat, Citation, Trace, Compare, and LangGraph structured-output schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class SearchFilters(BaseModel):
    arxiv_ids: list[str] | None = None
    categories: list[str] | None = None
    section_buckets: list[str] | None = None
    chunk_type: Literal["text", "table"] | None = None
    year_min: int | None = None
    year_max: int | None = None


class ChatRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1200)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
    use_cache: bool = Field(default=True)
    filters: SearchFilters | None = None


class Citation(BaseModel):
    index: int
    arxiv_id: str
    short_name: str
    title: str
    year: int
    section: str
    section_bucket: str
    chunk_type: str
    page_start: int
    page_end: int
    snippet: str
    score: float
    pdf_url: str
    table_caption: str = ""


class TraceStep(BaseModel):
    node: str
    status: Literal["ok", "skipped", "retry", "fallback", "abstain"] = "ok"
    duration_ms: float
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    route: str = "general_corpus"
    verdict: str = "sufficient"
    cache_hit: Literal["none", "L1", "L2"] = "none"
    total_latency_ms: float
    model_used: str = ""


class NaiveResult(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    total_latency_ms: float
    model_used: str = ""


class CompareRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1200)
    use_cache: bool = Field(default=False)


class CompareResponse(BaseModel):
    query: str
    naive: NaiveResult
    advanced: ChatResponse


# --- Structured LLM Outputs used inside LangGraph Nodes ---


class RoutePlanOutput(BaseModel):
    route: Literal["single_paper", "cross_paper", "general_corpus", "out_of_scope"] = "general_corpus"
    target_arxiv_ids: list[str] = Field(default_factory=list, max_length=4)
    section_buckets: list[str] = Field(default_factory=list, max_length=3)
    prefer_tables: bool = False
    sub_queries: list[str] = Field(default_factory=list, max_length=3)
    reasoning: str = ""


class EvidenceGradeOutput(BaseModel):
    verdict: Literal["sufficient", "partial", "insufficient"] = "sufficient"
    relevance_score: float = Field(default=0.7, ge=0.0, le=1.0)
    missing_info: str = ""
    refined_query: str = ""
    reasoning: str = ""
