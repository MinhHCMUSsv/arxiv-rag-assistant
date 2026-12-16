"""FastAPI application entrypoint with lifespan dependency container, CORS, and rate limiting."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from backend.app.api.routes_chat import router as chat_router
from backend.app.api.routes_corpus import router as corpus_router
from backend.app.config import Settings, get_settings
from backend.app.rag.advanced_graph import AdvancedRAGGraph
from backend.app.rag.naive_pipeline import NaiveRAGPipeline
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.llm_router import LLMRouter
from backend.app.services.observability import ObservabilityService
from backend.app.services.reranker import JinaReranker
from backend.app.services.vector_store import VectorStoreService


@dataclass
class AppContainer:
    settings: Settings
    llm: LLMRouter
    embeddings: EmbeddingService
    reranker: JinaReranker
    vector_store: VectorStoreService
    observability: ObservabilityService
    naive_rag: NaiveRAGPipeline
    advanced_rag: AdvancedRAGGraph

    async def aclose(self) -> None:
        await self.llm.aclose()
        await self.embeddings.aclose()
        await self.reranker.aclose()
        self.observability.shutdown()


def build_container(settings: Settings) -> AppContainer:
    llm = LLMRouter(settings)
    embeddings = EmbeddingService(settings)
    reranker = JinaReranker(settings)
    vector_store = VectorStoreService(settings)
    observability = ObservabilityService(settings)
    naive_rag = NaiveRAGPipeline(embeddings=embeddings, vector_store=vector_store, llm=llm)
    advanced_rag = AdvancedRAGGraph(
        settings=settings,
        llm=llm,
        embeddings=embeddings,
        vector_store=vector_store,
        reranker=reranker,
        observability=observability,
    )
    return AppContainer(
        settings=settings,
        llm=llm,
        embeddings=embeddings,
        reranker=reranker,
        vector_store=vector_store,
        observability=observability,
        naive_rag=naive_rag,
        advanced_rag=advanced_rag,
    )


def create_app(container_override: AppContainer | None = None) -> FastAPI:
    settings = container_override.settings if container_override else get_settings()
    limiter = Limiter(
        key_func=get_remote_address,
        default_limits=[f"{settings.rate_limit_per_minute}/minute"],
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container_override is not None:
            app.state.container = container_override
            yield
            return
        container = build_container(settings)
        app.state.container = container
        try:
            yield
        finally:
            await container.aclose()

    app = FastAPI(
        title="ArXivMind API",
        description="Cross-Paper Scientific Research & Benchmark Assistant (Corrective & Agentic RAG)",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(corpus_router)
    app.include_router(chat_router)

    @app.get("/", tags=["root"])
    async def root() -> dict[str, str]:
        return {"service": "ArXivMind API", "docs": "/docs", "health": "/api/health"}

    return app


app = create_app()
