"""FastAPI contract tests for corpus, health, sync chat, SSE stream, and compare endpoints."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import AppContainer, create_app
from backend.app.rag.advanced_graph import AdvancedRAGGraph
from backend.app.rag.naive_pipeline import NaiveRAGPipeline
from backend.app.schemas.chat import EvidenceGradeOutput, RoutePlanOutput
from backend.app.services.observability import ObservabilityService
from backend.tests.test_langgraph import (
    SAMPLE_CHUNKS,
    FakeEmbeddings,
    FakeLLMRouter,
    FakeReranker,
    FakeVectorStore,
)


class MockVectorStoreWithHealth(FakeVectorStore):
    async def health_check(self) -> tuple[bool, dict[str, int]]:
        return True, {"arxiv_naive": 5611, "arxiv_advanced": 4417, "semantic_cache": 0}

    async def search_naive(self, dense_vector: list[float], limit: int = 5) -> list[dict[str, Any]]:
        return SAMPLE_CHUNKS[:1]


def _make_test_client() -> TestClient:
    settings = Settings(_env_file=None, langfuse_public_key="", langfuse_secret_key="", rate_limit_per_minute=100)
    llm = FakeLLMRouter(
        route_plan=RoutePlanOutput(
            route="single_paper",
            target_arxiv_ids=["2310.11511"],
            sub_queries=["Self-RAG reflection tokens"],
        ),
        grades=[EvidenceGradeOutput(verdict="sufficient", relevance_score=0.93)],
    )
    emb = FakeEmbeddings()
    vs = MockVectorStoreWithHealth(settings, SAMPLE_CHUNKS)
    reranker = FakeReranker()
    obs = ObservabilityService(settings)
    container = AppContainer(
        settings=settings,
        llm=llm,
        embeddings=emb,
        reranker=reranker,
        vector_store=vs,
        observability=obs,
        naive_rag=NaiveRAGPipeline(embeddings=emb, vector_store=vs, llm=llm),
        advanced_rag=AdvancedRAGGraph(
            settings=settings,
            llm=llm,
            embeddings=emb,
            vector_store=vs,
            reranker=reranker,
            observability=obs,
        ),
    )
    app = create_app(container_override=container)
    return TestClient(app)


def test_health_and_papers_endpoints() -> None:
    with _make_test_client() as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["qdrant_connected"] is True
        assert body["collections"]["arxiv_advanced"] == 4417

        p_all = client.get("/api/papers")
        assert p_all.status_code == 200
        assert p_all.json()["total_papers"] == 45

        p_doc = client.get("/api/papers", params={"category": "document_ai", "q": "Docling"})
        assert p_doc.status_code == 200
        assert p_doc.json()["total_papers"] >= 2  # Docling + SmolDocling


def test_chat_sync_stream_and_compare_endpoints() -> None:
    with _make_test_client() as client:
        r_sync = client.post("/api/chat", json={"query": "How does Self-RAG work?"})
        assert r_sync.status_code == 200
        data = r_sync.json()
        assert data["route"] == "single_paper"
        assert len(data["citations"]) == 1
        assert len(data["trace"]) >= 4

        r_stream = client.post("/api/chat/stream", json={"query": "How does Self-RAG work?", "use_cache": False})
        assert r_stream.status_code == 200
        assert "event: trace_step" in r_stream.text
        assert "event: citations" in r_stream.text
        assert "event: token" in r_stream.text
        assert "event: done" in r_stream.text

        r_cmp = client.post("/api/chat/compare", json={"query": "How does Self-RAG work?"})
        assert r_cmp.status_code == 200
        cmp_data = r_cmp.json()
        assert cmp_data["naive"]["answer"]
        assert cmp_data["advanced"]["route"] == "single_paper"
