"""Typed LangGraph State for ArXivMind Corrective & Agentic RAG."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class RAGGraphState(TypedDict, total=False):
    # Inputs
    raw_query: str
    history: list[dict[str, str]]
    use_cache: bool
    user_filters: dict[str, Any] | None

    # Normalized query & embedding (reused across cache & retrieval)
    standalone_query: str
    query_dense_vector: list[float] | None

    # Cache
    cache_hit: Literal["none", "L1", "L2"]
    cached_payload: dict[str, Any] | None

    # Routing & Query Plan
    route: Literal["single_paper", "cross_paper", "general_corpus", "out_of_scope"]
    target_arxiv_ids: list[str]
    section_buckets: list[str]
    prefer_tables: bool
    sub_queries: list[str]

    # Retrieval & Reranking
    retrieved_chunks: list[dict[str, Any]]
    used_reranker: bool

    # Evidence Grading & Self-Correction
    verdict: Literal["sufficient", "partial", "insufficient", "out_of_scope"]
    relevance_score: float
    missing_info: str
    retry_count: int

    # Final Output & Trace
    answer: str
    citations: list[dict[str, Any]]
    model_used: str
    trace: list[dict[str, Any]]
