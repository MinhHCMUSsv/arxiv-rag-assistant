"""Qdrant Cloud retrieval (Naive + Hybrid Dense/BM25 RRF) and 2-Tier Semantic Cache."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import uuid
from typing import Any

from cachetools import TTLCache
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    PointStruct,
    Prefetch,
    Range,
    SparseVector,
)

from backend.app.config import Settings
from backend.app.schemas.chat import SearchFilters

logger = logging.getLogger(__name__)


def normalize_cache_key(query: str, corpus_version: str) -> str:
    collapsed = re.sub(r"\s+", " ", query.strip().lower())
    return f"{corpus_version}::{collapsed}"


def _build_qdrant_filter(filters: SearchFilters | None) -> Filter | None:
    if filters is None:
        return None
    must: list[Any] = []
    if filters.arxiv_ids:
        must.append(FieldCondition(key="arxiv_id", match=MatchAny(any=filters.arxiv_ids)))
    if filters.categories:
        must.append(FieldCondition(key="category", match=MatchAny(any=filters.categories)))
    if filters.section_buckets:
        must.append(FieldCondition(key="section_bucket", match=MatchAny(any=filters.section_buckets)))
    if filters.chunk_type:
        must.append(FieldCondition(key="chunk_type", match=MatchValue(value=filters.chunk_type)))
    if filters.year_min is not None or filters.year_max is not None:
        must.append(
            FieldCondition(
                key="year",
                range=Range(gte=filters.year_min, lte=filters.year_max),
            )
        )
    return Filter(must=must) if must else None


def _point_to_chunk_dict(point: Any) -> dict[str, Any]:
    payload = dict(point.payload or {})
    payload["point_id"] = str(point.id)
    payload["score"] = float(getattr(point, "score", 0.0) or 0.0)
    return payload


class VectorStoreService:
    """Handles Qdrant Cloud queries (Naive + Hybrid RRF) and 2-Tier (L1 RAM + L2 Qdrant) Semantic Cache."""

    def __init__(self, settings: Settings, client: QdrantClient | None = None) -> None:
        self.settings = settings
        self._client = client
        self._l1_cache: TTLCache[str, dict[str, Any]] = TTLCache(
            maxsize=settings.l1_cache_maxsize,
            ttl=settings.l1_cache_ttl_seconds,
        )

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            if not self.settings.qdrant_url or not self.settings.qdrant_api_key:
                raise RuntimeError("QDRANT_URL / QDRANT_API_KEY not configured")
            self._client = QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                timeout=30.0,
            )
        return self._client

    async def health_check(self) -> tuple[bool, dict[str, int]]:
        def _check() -> tuple[bool, dict[str, int]]:
            cols = self.client.get_collections().collections
            counts: dict[str, int] = {}
            for col in cols:
                info = self.client.get_collection(col.name)
                counts[col.name] = int(info.points_count or 0)
            return True, counts

        try:
            return await asyncio.to_thread(_check)
        except Exception as exc:
            logger.warning("Qdrant health check failed: %s", exc)
            return False, {}

    async def search_naive(self, dense_vector: list[float], limit: int = 5) -> list[dict[str, Any]]:
        def _run() -> list[dict[str, Any]]:
            res = self.client.query_points(
                collection_name=self.settings.qdrant_collection_naive,
                query=dense_vector,
                limit=limit,
                with_payload=True,
            )
            return [_point_to_chunk_dict(p) for p in res.points]

        return await asyncio.to_thread(_run)

    async def search_advanced_dense_only(
        self,
        dense_vector: list[float],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Stage 2 Ablation search: Docling + Contextual chunks using Dense vector ONLY (BM25 disabled)."""

        def _run() -> list[dict[str, Any]]:
            res = self.client.query_points(
                collection_name=self.settings.qdrant_collection_advanced,
                query=dense_vector,
                using="dense",
                limit=limit,
                with_payload=True,
            )
            return [_point_to_chunk_dict(p) for p in res.points]

        return await asyncio.to_thread(_run)

    async def search_hybrid(
        self,
        *,
        dense_vector: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        limit: int = 25,
        filters: SearchFilters | None = None,
    ) -> list[dict[str, Any]]:
        q_filter = _build_qdrant_filter(filters)

        def _run() -> list[dict[str, Any]]:
            prefetches = [
                Prefetch(query=dense_vector, using="dense", limit=max(limit, 30), filter=q_filter),
            ]
            if sparse_indices:
                prefetches.append(
                    Prefetch(
                        query=SparseVector(indices=sparse_indices, values=sparse_values),
                        using="bm25",
                        limit=max(limit, 30),
                        filter=q_filter,
                    )
                )
            res = self.client.query_points(
                collection_name=self.settings.qdrant_collection_advanced,
                prefetch=prefetches,
                query=FusionQuery(fusion=Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
            return [_point_to_chunk_dict(p) for p in res.points]

        return await asyncio.to_thread(_run)

    async def fetch_table_siblings(self, arxiv_id: str, page_start: int) -> list[dict[str, Any]]:
        """Fetch all table chunks from the same (arxiv_id, page) to stitch split benchmark tables."""

        def _scroll() -> list[dict[str, Any]]:
            points, _ = self.client.scroll(
                collection_name=self.settings.qdrant_collection_advanced,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(key="arxiv_id", match=MatchValue(value=arxiv_id)),
                        FieldCondition(key="chunk_type", match=MatchValue(value="table")),
                    ]
                ),
                limit=20,
                with_payload=True,
                with_vectors=False,
            )
            siblings = [
                _point_to_chunk_dict(p)
                for p in points
                if int((p.payload or {}).get("page_start", -1)) == page_start
            ]
            return sorted(siblings, key=lambda c: int(c.get("chunk_index", 0)))

        try:
            return await asyncio.to_thread(_scroll)
        except Exception as exc:
            logger.warning("Table sibling scroll failed (%s)", exc)
            return []

    # --- 2-Tier Semantic Cache (L1 RAM Exact + L2 Qdrant Vector Cosine >= 0.96) ---

    def check_l1_cache(self, query: str) -> dict[str, Any] | None:
        key = normalize_cache_key(query, self.settings.corpus_version)
        return self._l1_cache.get(key)

    async def check_l2_cache(self, query_vector: list[float]) -> dict[str, Any] | None:
        now = time.time()

        def _search() -> dict[str, Any] | None:
            res = self.client.query_points(
                collection_name=self.settings.qdrant_collection_cache,
                query=query_vector,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="corpus_version",
                            match=MatchValue(value=self.settings.corpus_version),
                        )
                    ]
                ),
                score_threshold=self.settings.semantic_cache_threshold,
                limit=1,
                with_payload=True,
            )
            if not res.points:
                return None
            pt = res.points[0]
            payload = dict(pt.payload or {})
            if float(payload.get("expires_at", 0)) < now:
                return None
            payload["cache_similarity"] = float(pt.score)
            return payload

        try:
            return await asyncio.to_thread(_search)
        except Exception as exc:
            logger.warning("L2 Qdrant semantic cache lookup failed (%s); treating as miss", exc)
            return None

    async def store_cache(
        self,
        *,
        query: str,
        query_vector: list[float] | None,
        answer: str,
        citations: list[dict[str, Any]],
        route: str,
        verdict: str,
        model_used: str,
    ) -> None:
        key = normalize_cache_key(query, self.settings.corpus_version)
        now = time.time()
        payload = {
            "query": query,
            "answer": answer,
            "citations": citations,
            "route": route,
            "verdict": verdict,
            "model_used": model_used,
            "corpus_version": self.settings.corpus_version,
            "created_at": now,
            "expires_at": now + self.settings.semantic_cache_ttl_seconds,
        }
        self._l1_cache[key] = payload

        if not query_vector:
            return

        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"cache:{hashlib.sha256(key.encode()).hexdigest()}"))

        def _upsert() -> None:
            self.client.upsert(
                collection_name=self.settings.qdrant_collection_cache,
                points=[PointStruct(id=point_id, vector=query_vector, payload=payload)],
                wait=False,
            )

        try:
            await asyncio.to_thread(_upsert)
        except Exception as exc:
            logger.warning("L2 semantic cache upsert failed (%s)", exc)
