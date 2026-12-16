"""Dense (Jina Embeddings v3 / Gemini Embedding) + Lightweight Sparse (Qdrant BM25) query embeddings."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from backend.app.config import Settings

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"


class EmbeddingService:
    """Computes dense vectors via Jina v3 (Task LoRA) or Gemini API, and sparse BM25 locally (<15MB RAM)."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=25.0)
        self._bm25: Any | None = None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _get_bm25(self) -> Any:
        if self._bm25 is None:
            from fastembed import SparseTextEmbedding

            self._bm25 = SparseTextEmbedding(model_name="Qdrant/bm25")
        return self._bm25

    async def embed_queries_dense_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed 1..N queries in a single batched API call with 429 retry/backoff."""
        if not texts:
            return []
        provider = self.settings.embedding_provider.strip().lower()
        if provider == "jina":
            if not self.settings.jina_api_key:
                raise RuntimeError("JINA_API_KEY is not configured")
            for attempt in range(1, 5):
                try:
                    resp = await self._client.post(
                        JINA_EMBED_URL,
                        headers={
                            "Authorization": f"Bearer {self.settings.jina_api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": self.settings.jina_embedding_model,
                            "task": "retrieval.query",
                            "dimensions": self.settings.embedding_dim,
                            "input": texts,
                        },
                        timeout=25.0,
                    )
                    if resp.status_code == 429 and attempt < 4:
                        await asyncio.sleep(2.5 * attempt)
                        continue
                    resp.raise_for_status()
                    data = sorted(resp.json().get("data", []), key=lambda x: x["index"])
                    if len(data) != len(texts):
                        raise RuntimeError(f"Jina embedding returned {len(data)} vectors for {len(texts)} inputs")
                    return [[float(v) for v in item["embedding"]] for item in data]
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 429 and attempt < 4:
                        await asyncio.sleep(2.5 * attempt)
                        continue
                    raise
            raise RuntimeError("Jina embedding failed after retries")

        # Gemini fallback (sequential per text)
        return [await self.embed_query_dense(t) for t in texts]

    async def embed_query_dense(self, text: str) -> list[float]:
        provider = self.settings.embedding_provider.strip().lower()
        if provider == "jina":
            vecs = await self.embed_queries_dense_batch([text])
            return vecs[0]

        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        model = self.settings.gemini_embedding_model
        resp = await self._client.post(
            f"{GEMINI_API_BASE}/{model}:embedContent",
            params={"key": self.settings.gemini_api_key},
            json={
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "taskType": "RETRIEVAL_QUERY",
                "outputDimensionality": self.settings.embedding_dim,
            },
            timeout=20.0,
        )
        resp.raise_for_status()
        values = resp.json().get("embedding", {}).get("values", [])
        if not values:
            raise RuntimeError("Gemini embedding returned empty vector")
        return [float(v) for v in values]

    async def embed_query_sparse(self, text: str) -> tuple[list[int], list[float]]:
        def _compute() -> tuple[list[int], list[float]]:
            bm25 = self._get_bm25()
            vec = next(bm25.query_embed(text))
            return vec.indices.tolist(), vec.values.tolist()

        return await asyncio.to_thread(_compute)

    async def embed_query_hybrid(self, text: str) -> tuple[list[float], list[int], list[float]]:
        dense, (indices, values) = await asyncio.gather(
            self.embed_query_dense(text),
            self.embed_query_sparse(text),
        )
        return dense, indices, values
