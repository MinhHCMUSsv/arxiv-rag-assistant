"""Health, 45-paper Corpus catalog, and Ablation Benchmark API routes."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Query, Request

from backend.app.config import ROOT_DIR
from backend.app.rag.corpus_catalog import load_corpus_catalog
from backend.app.schemas.document import BenchmarkResponse, CorpusResponse, HealthResponse

router = APIRouter(prefix="/api", tags=["corpus"])
BENCHMARK_RESULTS_PATH = ROOT_DIR / "eval" / "results" / "ablation_results.json"


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    container = request.app.state.container
    connected, collections = await container.vector_store.health_check()
    settings = container.settings
    return HealthResponse(
        status="ok" if connected else "degraded",
        corpus_version=settings.corpus_version,
        qdrant_connected=connected,
        collections=collections,
        models={
            "synthesis": settings.gemini_synthesis_model,
            "embedding": (
                settings.jina_embedding_model
                if settings.embedding_provider == "jina"
                else settings.gemini_embedding_model
            ),
            "router": settings.groq_fast_model,
            "grader": settings.groq_small_model,
            "reranker": settings.jina_rerank_model,
        },
    )


@router.get("/papers", response_model=CorpusResponse)
async def list_papers(
    category: str | None = Query(default=None, description="Filter by rag_retrieval | llm_agents | document_ai"),
    year: int | None = Query(default=None, description="Filter by publication year"),
    q: str | None = Query(default=None, description="Substring search on title, short_name, or arXiv ID"),
) -> CorpusResponse:
    corpus_version, all_papers = load_corpus_catalog()

    categories: dict[str, int] = {}
    for p in all_papers:
        categories[p.category] = categories.get(p.category, 0) + 1

    filtered = all_papers
    if category:
        filtered = [p for p in filtered if p.category == category]
    if year is not None:
        filtered = [p for p in filtered if p.year == year]
    if q:
        needle = q.strip().lower()
        filtered = [
            p
            for p in filtered
            if needle in p.short_name.lower()
            or needle in p.title.lower()
            or needle in p.arxiv_id.lower()
            or needle in p.focus.lower()
        ]

    return CorpusResponse(
        corpus_version=corpus_version,
        total_papers=len(filtered),
        categories=categories,
        papers=filtered,
    )


@router.get("/benchmark", response_model=BenchmarkResponse)
async def get_benchmark(request: Request) -> BenchmarkResponse:
    settings = request.app.state.container.settings
    if BENCHMARK_RESULTS_PATH.exists():
        raw: dict[str, Any] = json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
        return BenchmarkResponse(
            status="completed",
            corpus_version=raw.get("corpus_version", settings.corpus_version),
            stages=raw.get("stages", []),
            category_breakdown=raw.get("category_breakdown", {}),
            notes=raw.get("notes", ""),
        )
    return BenchmarkResponse(
        status="pending",
        corpus_version=settings.corpus_version,
        stages=[],
        category_breakdown={},
        notes="Phase 3 Ablation Study has not been executed yet.",
    )
