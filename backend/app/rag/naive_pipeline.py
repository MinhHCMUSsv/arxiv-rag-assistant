"""Stage 1 Naive RAG Baseline: single dense search on pypdf fixed chunks + single LLM call."""

from __future__ import annotations

import time
from typing import Any

from backend.app.schemas.chat import Citation, NaiveResult
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.llm_router import LLMRouter
from backend.app.services.vector_store import VectorStoreService

NAIVE_SYSTEM_PROMPT = (
    "You are a helpful AI research assistant. Answer the user's question using the provided context "
    "from arXiv papers. Cite arXiv IDs when possible."
)


def chunks_to_citations(chunks: list[dict[str, Any]]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, ch in enumerate(chunks, start=1):
        aid = str(ch.get("arxiv_id", "unknown"))
        raw = str(ch.get("raw_text") or ch.get("contextual_text") or "").strip()
        citations.append(
            Citation(
                index=idx,
                arxiv_id=aid,
                short_name=str(ch.get("short_name", aid)),
                title=str(ch.get("title", "")),
                year=int(ch.get("year", 0) or 0),
                section=str(ch.get("section", "Unknown")),
                section_bucket=str(ch.get("section_bucket", "other")),
                chunk_type=str(ch.get("chunk_type", "text")),
                page_start=int(ch.get("page_start", 1) or 1),
                page_end=int(ch.get("page_end", 1) or 1),
                snippet=raw[:1600],
                score=round(float(ch.get("score", 0.0) or 0.0), 4),
                pdf_url=f"https://arxiv.org/pdf/{aid}.pdf",
                table_caption=str(ch.get("table_caption", "")),
            )
        )
    return citations


class NaiveRAGPipeline:
    """Deliberately minimal Naive RAG baseline for side-by-side Demo & Ablation Stage 1."""

    def __init__(
        self,
        *,
        embeddings: EmbeddingService,
        vector_store: VectorStoreService,
        llm: LLMRouter,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.llm = llm

    async def run(self, query: str, top_k: int = 5) -> NaiveResult:
        t0 = time.perf_counter()
        q_vec = await self.embeddings.embed_query_dense(query)
        chunks = await self.vector_store.search_naive(q_vec, limit=top_k)

        context_blocks = [
            f"[{i}] arXiv:{c.get('arxiv_id')} (p.{c.get('page_start', '?')}):\n{c.get('raw_text', '')}"
            for i, c in enumerate(chunks, start=1)
        ]
        joined_context = "\n\n---\n\n".join(context_blocks)
        user_prompt = f"Context:\n\n{joined_context}\n\nQuestion: {query}"
        answer, model_used = await self.llm.generate_text(
            system=NAIVE_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=0.2,
            max_tokens=1400,
        )
        return NaiveResult(
            answer=answer,
            citations=chunks_to_citations(chunks),
            total_latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            model_used=model_used,
        )
