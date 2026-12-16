"""Cross-Encoder Reranker service using Jina Reranker v2 API with graceful fallback."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from backend.app.config import Settings

logger = logging.getLogger(__name__)
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"


class JinaReranker:
    """Reranks top hybrid-retrieved chunks using Jina Cross-Encoder v2 (multilingual)."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=20.0)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def rerank(
        self,
        *,
        query: str,
        chunks: list[dict[str, Any]],
        top_n: int = 6,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return (reranked_chunks, used_reranker). Falls back to RRF ordering on failure."""
        if not chunks:
            return [], False
        if not self.settings.jina_api_key:
            logger.warning("JINA_API_KEY missing; falling back to RRF ranking.")
            return chunks[:top_n], False

        docs = [c.get("contextual_text") or c.get("raw_text", "") for c in chunks]
        try:
            resp = await self._client.post(
                JINA_RERANK_URL,
                headers={
                    "Authorization": f"Bearer {self.settings.jina_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.settings.jina_rerank_model,
                    "query": query,
                    "top_n": min(top_n, len(docs)),
                    "documents": docs,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])

            reranked: list[dict[str, Any]] = []
            for item in results:
                idx = int(item["index"])
                if 0 <= idx < len(chunks):
                    enriched = dict(chunks[idx])
                    enriched["rerank_score"] = float(item.get("relevance_score", 0.0))
                    enriched["score"] = enriched["rerank_score"]
                    reranked.append(enriched)
            return reranked, True
        except Exception as exc:
            logger.warning("Jina reranker failed (%s); degrading gracefully to RRF top-%d", exc, top_n)
            return chunks[:top_n], False
