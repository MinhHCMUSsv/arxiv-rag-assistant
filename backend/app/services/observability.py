"""Langfuse Cloud observability wrapper with safe no-op fallback for tests/offline dev."""

from __future__ import annotations

import logging
from typing import Any

from backend.app.config import Settings
from backend.app.schemas.chat import ChatResponse

logger = logging.getLogger(__name__)


class ObservabilityService:
    """Records ArXivMind RAG traces and node timings to Langfuse Cloud."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Any | None = None
        self._enabled = bool(
            settings.langfuse_public_key
            and settings.langfuse_secret_key
            and not settings.langfuse_public_key.startswith("pk-lf-your")
        )
        if self._enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            except Exception as exc:
                logger.warning("Failed to initialize Langfuse client: %s", exc)
                self._enabled = False

    def log_rag_trace(self, *, query: str, response: ChatResponse, mode: str = "advanced") -> None:
        """Persist a structured trace with spans/metadata to Langfuse (supports SDK v2 & v3)."""
        if not self._enabled or self._client is None:
            return
        try:
            metadata = {
                "mode": mode,
                "route": response.route,
                "verdict": response.verdict,
                "cache_hit": response.cache_hit,
                "model_used": response.model_used,
                "total_latency_ms": response.total_latency_ms,
                "citation_count": len(response.citations),
                "trace_steps": [s.model_dump() for s in response.trace],
            }
            if hasattr(self._client, "trace"):
                trace = self._client.trace(
                    name=f"arxivmind.{mode}",
                    input={"query": query},
                    output={"answer": response.answer[:1000]},
                    metadata=metadata,
                    tags=[mode, response.route, f"cache:{response.cache_hit}"],
                )
                for step in response.trace:
                    trace.span(
                        name=step.node,
                        input=step.metadata,
                        output={"summary": step.summary, "status": step.status},
                        metadata={"duration_ms": step.duration_ms},
                    )
            elif hasattr(self._client, "start_span"):
                span = self._client.start_span(
                    name=f"arxivmind.{mode}",
                    input={"query": query},
                    output={"answer": response.answer[:1000]},
                    metadata=metadata,
                )
                span.end()
            self._client.flush()
        except Exception as exc:
            logger.warning("Langfuse trace logging skipped due to error: %s", exc)

    def shutdown(self) -> None:
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:
                pass
