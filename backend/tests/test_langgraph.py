"""Unit tests for LangGraph Corrective & Agentic RAG branches (zero live API calls)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from backend.app.config import Settings
from backend.app.rag.advanced_graph import AdvancedRAGGraph
from backend.app.schemas.chat import ChatMessage, ChatRequest, EvidenceGradeOutput, RoutePlanOutput
from backend.app.services.observability import ObservabilityService
from backend.app.services.vector_store import VectorStoreService


class FakeLLMRouter:
    def __init__(
        self,
        *,
        route_plan: RoutePlanOutput,
        grades: list[EvidenceGradeOutput],
        synthesis_text: str = "Self-RAG uses reflection tokens [arXiv:2310.11511, Sec. 3 Method, p.3].",
        rewritten_query: str = "What are the limitations of Self-RAG?",
    ) -> None:
        self.route_plan = route_plan
        self.grades = list(grades)
        self.grade_calls = 0
        self.synthesis_text = synthesis_text
        self.rewritten_query = rewritten_query

    async def structured_json(self, *, system: str, user: str, schema: Any, prefer_small: bool = True) -> tuple[Any, str]:
        if schema is RoutePlanOutput:
            return self.route_plan, "groq:openai/gpt-oss-120b"
        if schema is EvidenceGradeOutput:
            idx = min(self.grade_calls, len(self.grades) - 1)
            self.grade_calls += 1
            return self.grades[idx], "groq:openai/gpt-oss-20b"
        raise AssertionError(f"Unexpected schema: {schema}")

    async def generate_text(self, *, system: str, user: str, **kwargs: Any) -> tuple[str, str]:
        if "Conversation History:" in user:
            return self.rewritten_query, "groq:openai/gpt-oss-20b"
        return self.synthesis_text, "gemini:gemini-2.5-flash"

    async def stream_text(self, *, system: str, user: str, **kwargs: Any) -> AsyncIterator[tuple[str, str]]:
        for tok in self.synthesis_text.split(" "):
            yield tok + " ", "gemini:gemini-2.5-flash"


class FakeEmbeddings:
    def __init__(self) -> None:
        self.dense_calls = 0

    async def embed_query_dense(self, text: str) -> list[float]:
        self.dense_calls += 1
        return [0.1] * 8

    async def embed_query_hybrid(self, text: str) -> tuple[list[float], list[int], list[float]]:
        self.dense_calls += 1
        return [0.1] * 8, [1, 2], [1.0, 0.5]


class FakeVectorStore(VectorStoreService):
    def __init__(self, settings: Settings, chunks: list[dict[str, Any]], l2_hit: dict[str, Any] | None = None) -> None:
        super().__init__(settings, client=None)
        self._chunks = chunks
        self._l2_hit = l2_hit
        self.hybrid_filters_seen: list[Any] = []
        self.stored_cache_queries: list[str] = []

    async def search_hybrid(self, *, dense_vector, sparse_indices, sparse_values, limit=25, filters=None):
        self.hybrid_filters_seen.append(filters)
        if filters and filters.arxiv_ids:
            scoped = [c for c in self._chunks if c["arxiv_id"] in filters.arxiv_ids]
            if scoped:
                return scoped
        return list(self._chunks)

    async def check_l2_cache(self, query_vector: list[float]) -> dict[str, Any] | None:
        return self._l2_hit

    async def fetch_table_siblings(self, arxiv_id: str, page_start: int) -> list[dict[str, Any]]:
        return []

    async def store_cache(self, **kwargs: Any) -> None:
        self.stored_cache_queries.append(kwargs["query"])
        # Still populate L1 cache so repeat exact query hits L1
        key = f"{self.settings.corpus_version}::{kwargs['query'].strip().lower()}"
        self._l1_cache[key] = {
            "answer": kwargs["answer"],
            "citations": kwargs["citations"],
            "route": kwargs["route"],
            "verdict": kwargs["verdict"],
            "model_used": kwargs["model_used"],
        }


class FakeReranker:
    async def rerank(self, *, query: str, chunks: list[dict[str, Any]], top_n: int = 6):
        return chunks[:top_n], True


SAMPLE_CHUNKS = [
    {
        "point_id": "pt-1",
        "arxiv_id": "2310.11511",
        "short_name": "Self-RAG",
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
        "year": 2023,
        "section": "3 Method",
        "section_bucket": "method",
        "chunk_type": "text",
        "page_start": 3,
        "page_end": 3,
        "raw_text": "Self-RAG trains a single LM to generate reflection tokens for adaptive retrieval.",
        "contextual_text": "[Paper: Self-RAG (2023)] Self-RAG reflection tokens.",
        "score": 0.91,
    },
    {
        "point_id": "pt-2",
        "arxiv_id": "2401.15884",
        "short_name": "Corrective RAG (CRAG)",
        "title": "Corrective Retrieval Augmented Generation",
        "year": 2024,
        "section": "3 Method",
        "section_bucket": "method",
        "chunk_type": "text",
        "page_start": 4,
        "page_end": 4,
        "raw_text": "CRAG uses a lightweight retrieval evaluator classifying docs into Correct, Ambiguous, Incorrect.",
        "contextual_text": "[Paper: CRAG (2024)] Retrieval evaluator.",
        "score": 0.89,
    },
]


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,
        langfuse_public_key="",
        langfuse_secret_key="",
        max_retries=1,
    )


def test_single_paper_flow_and_l1_cache_hit() -> None:
    settings = _make_settings()
    llm = FakeLLMRouter(
        route_plan=RoutePlanOutput(
            route="single_paper",
            target_arxiv_ids=["2310.11511"],
            section_buckets=["method"],
            sub_queries=["Self-RAG reflection tokens"],
        ),
        grades=[EvidenceGradeOutput(verdict="sufficient", relevance_score=0.92)],
    )
    vs = FakeVectorStore(settings, SAMPLE_CHUNKS)
    emb = FakeEmbeddings()
    graph = AdvancedRAGGraph(
        settings=settings,
        llm=llm,
        embeddings=emb,
        vector_store=vs,
        reranker=FakeReranker(),
        observability=ObservabilityService(settings),
    )

    first = asyncio.run(graph.run(ChatRequest(query="How does Self-RAG work?")))
    assert first.cache_hit == "none"
    assert first.route == "single_paper"
    assert first.verdict == "sufficient"
    assert len(first.citations) == 1
    assert first.citations[0].arxiv_id == "2310.11511"
    assert "reflection tokens" in first.answer
    assert len(vs.stored_cache_queries) == 1

    # Second identical call must hit L1 RAM cache with zero extra embeddings
    calls_before = emb.dense_calls
    second = asyncio.run(graph.run(ChatRequest(query="How does Self-RAG work?")))
    assert second.cache_hit == "L1"
    assert second.answer == first.answer
    assert emb.dense_calls == calls_before


def test_out_of_scope_refuses_without_retrieval() -> None:
    settings = _make_settings()
    llm = FakeLLMRouter(
        route_plan=RoutePlanOutput(route="out_of_scope", sub_queries=[]),
        grades=[],
    )
    vs = FakeVectorStore(settings, SAMPLE_CHUNKS)
    graph = AdvancedRAGGraph(
        settings=settings,
        llm=llm,
        embeddings=FakeEmbeddings(),
        vector_store=vs,
        reranker=FakeReranker(),
        observability=ObservabilityService(settings),
    )

    res = asyncio.run(graph.run(ChatRequest(query="What is the weather in Ho Chi Minh City?")))
    assert res.route == "out_of_scope"
    assert res.verdict == "out_of_scope"
    assert res.citations == []
    assert len(vs.hybrid_filters_seen) == 0
    assert "Out of Scope" in res.answer


def test_corrective_retry_capped_at_one_then_strict_abstention() -> None:
    settings = _make_settings()
    llm = FakeLLMRouter(
        route_plan=RoutePlanOutput(
            route="general_corpus",
            target_arxiv_ids=["9999.99999"],  # Invalid ID must be stripped!
            sub_queries=["DeepSeek-R1 GRPO reward"],
        ),
        grades=[
            EvidenceGradeOutput(
                verdict="insufficient",
                relevance_score=0.1,
                missing_info="DeepSeek-R1 is not in the 45-paper corpus.",
                refined_query="DeepSeek-R1 reinforcement learning reasoning",
            ),
            EvidenceGradeOutput(
                verdict="insufficient",
                relevance_score=0.05,
                missing_info="DeepSeek-R1 is not in the 45-paper corpus.",
            ),
        ],
    )
    vs = FakeVectorStore(settings, SAMPLE_CHUNKS)
    graph = AdvancedRAGGraph(
        settings=settings,
        llm=llm,
        embeddings=FakeEmbeddings(),
        vector_store=vs,
        reranker=FakeReranker(),
        observability=ObservabilityService(settings),
    )

    res = asyncio.run(graph.run(ChatRequest(query="What is DeepSeek-R1's pass@1 on AIME 2024?")))
    assert res.verdict == "insufficient"
    assert llm.grade_calls == 2  # Initial attempt + exactly 1 retry, then abstain (no infinite loop!)
    assert "Insufficient Evidence" in res.answer
    trace_nodes = [s.node for s in res.trace]
    assert "refine_query" in trace_nodes
    assert "abstain" in trace_nodes
    assert len(vs.stored_cache_queries) == 0  # Never cache abstentions


def test_cross_paper_fanout_and_multi_turn_rewrite() -> None:
    settings = _make_settings()
    llm = FakeLLMRouter(
        route_plan=RoutePlanOutput(
            route="cross_paper",
            target_arxiv_ids=["2310.11511", "2401.15884"],
            sub_queries=["Self-RAG mechanism", "CRAG retrieval evaluator"],
        ),
        grades=[EvidenceGradeOutput(verdict="sufficient", relevance_score=0.95)],
        rewritten_query="Compare Self-RAG and CRAG retrieval mechanisms",
    )
    vs = FakeVectorStore(settings, SAMPLE_CHUNKS)
    graph = AdvancedRAGGraph(
        settings=settings,
        llm=llm,
        embeddings=FakeEmbeddings(),
        vector_store=vs,
        reranker=FakeReranker(),
        observability=ObservabilityService(settings),
    )

    req = ChatRequest(
        query="Compare it with CRAG",
        history=[ChatMessage(role="user", content="Explain Self-RAG.")],
    )
    res = asyncio.run(graph.run(req))
    assert res.route == "cross_paper"
    assert {c.arxiv_id for c in res.citations} == {"2310.11511", "2401.15884"}
    assert len(vs.hybrid_filters_seen) == 2  # Balanced fan-out: 1 scoped query per paper
    assert res.trace[0].node == "rewrite_history"
    assert res.trace[0].status == "ok"


def test_sse_stream_emits_trace_citations_tokens_done() -> None:
    settings = _make_settings()
    llm = FakeLLMRouter(
        route_plan=RoutePlanOutput(route="single_paper", target_arxiv_ids=["2310.11511"], sub_queries=["Self-RAG"]),
        grades=[EvidenceGradeOutput(verdict="sufficient", relevance_score=0.9)],
    )
    vs = FakeVectorStore(settings, SAMPLE_CHUNKS)
    graph = AdvancedRAGGraph(
        settings=settings,
        llm=llm,
        embeddings=FakeEmbeddings(),
        vector_store=vs,
        reranker=FakeReranker(),
        observability=ObservabilityService(settings),
    )

    async def _collect() -> list[tuple[str, dict[str, Any]]]:
        events: list[tuple[str, dict[str, Any]]] = []
        async for ev, data in graph.stream(ChatRequest(query="Explain Self-RAG", use_cache=False)):
            events.append((ev, data))
        return events

    events = asyncio.run(_collect())
    names = [e[0] for e in events]
    assert "trace_step" in names
    assert "citations" in names
    assert "token" in names
    assert names[-1] == "done"
    assert "reflection tokens" in events[-1][1]["answer"]
