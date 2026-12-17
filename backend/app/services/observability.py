"""Langfuse Cloud observability wrapper (native Langfuse SDK v5 OpenTelemetry observations)."""

from __future__ import annotations

import logging
from typing import Any

from backend.app.config import Settings
from backend.app.schemas.chat import ChatResponse

logger = logging.getLogger(__name__)

NODE_AS_TYPE: dict[str, str] = {
    "retrieve_and_rerank": "retriever",
    "grade_evidence": "evaluator",
    "synthesize_cited": "generation",
    "abstain": "guardrail",
    "out_of_scope": "guardrail",
}


class ObservabilityService:
    """Records ArXivMind RAG traces, nested LangGraph node observations, and scores to Langfuse Cloud."""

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
                    base_url=settings.langfuse_host,
                )
            except Exception as exc:
                logger.warning("Failed to initialize Langfuse client: %s", exc)
                self._enabled = False

    def log_rag_trace(self, *, query: str, response: ChatResponse, mode: str = "advanced") -> str | None:
        """Persist a nested OpenTelemetry observation tree to Langfuse v5 and return trace_id."""
        if not self._enabled or self._client is None:
            return None
        try:
            metadata = {
                "mode": mode,
                "route": response.route,
                "verdict": response.verdict,
                "cache_hit": response.cache_hit,
                "model_used": response.model_used,
                "total_latency_ms": response.total_latency_ms,
                "citation_count": len(response.citations),
                "corpus_version": self.settings.corpus_version,
            }

            if hasattr(self._client, "start_as_current_observation"):
                with self._client.start_as_current_observation(
                    name=f"arxivmind.{mode}",
                    as_type="agent",
                    input={"query": query},
                    metadata=metadata,
                ) as root:
                    for step in response.trace:
                        obs_type = NODE_AS_TYPE.get(step.node, "span")
                        with self._client.start_as_current_observation(
                            name=step.node,
                            as_type=obs_type,
                            input=step.metadata,
                            output={"summary": step.summary, "status": step.status},
                            metadata={"duration_ms": step.duration_ms},
                        ):
                            pass
                    root.update(output={"answer": response.answer[:1200], "route": response.route, "verdict": response.verdict})
                    trace_id = getattr(root, "trace_id", None)
                self._client.flush()
                return str(trace_id) if trace_id else None

            # Legacy SDK v2 fallback
            if hasattr(self._client, "trace"):
                trace = self._client.trace(
                    name=f"arxivmind.{mode}",
                    input={"query": query},
                    output={"answer": response.answer[:1200]},
                    metadata=metadata,
                )
                self._client.flush()
                return str(getattr(trace, "id", ""))
            return None
        except Exception as exc:
            logger.warning("Langfuse trace logging skipped due to error: %s", exc)
            return None

    def shutdown(self) -> None:
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:
                pass
