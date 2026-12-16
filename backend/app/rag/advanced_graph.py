"""Compiled LangGraph Corrective & Agentic RAG runner (sync JSON + real-time SSE stream)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from langgraph.graph import END, START, StateGraph

from backend.app.config import Settings
from backend.app.rag.graph_nodes import SYNTHESIS_SYSTEM, RAGGraphNodes, build_synthesis_prompt
from backend.app.rag.graph_state import RAGGraphState
from backend.app.schemas.chat import ChatRequest, ChatResponse, Citation, TraceStep
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.llm_router import LLMRouter
from backend.app.services.observability import ObservabilityService
from backend.app.services.reranker import JinaReranker
from backend.app.services.vector_store import VectorStoreService


class AdvancedRAGGraph:
    """LangGraph StateGraph implementing Corrective RAG with 2-Tier Semantic Cache & SSE streaming."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMRouter,
        embeddings: EmbeddingService,
        vector_store: VectorStoreService,
        reranker: JinaReranker,
        observability: ObservabilityService,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.observability = observability
        self.nodes = RAGGraphNodes(
            settings=settings,
            llm=llm,
            embeddings=embeddings,
            vector_store=vector_store,
            reranker=reranker,
        )
        self.full_graph = self._compile_graph(include_synthesis=True)
        self.prepare_graph = self._compile_graph(include_synthesis=False)

    def _compile_graph(self, *, include_synthesis: bool) -> Any:
        builder: StateGraph = StateGraph(RAGGraphState)

        builder.add_node("rewrite_history", self.nodes.rewrite_history)
        builder.add_node("check_cache", self.nodes.check_cache)
        builder.add_node("route_and_plan", self.nodes.route_and_plan)
        builder.add_node("out_of_scope", self.nodes.out_of_scope)
        builder.add_node("retrieve_and_rerank", self.nodes.retrieve_and_rerank)
        builder.add_node("grade_evidence", self.nodes.grade_evidence)
        builder.add_node("refine_query", self.nodes.refine_query)
        builder.add_node("abstain", self.nodes.abstain)
        if include_synthesis:
            builder.add_node("synthesize_cited", self.nodes.synthesize_cited)
            builder.add_node("update_cache", self.nodes.update_cache)

        builder.add_edge(START, "rewrite_history")
        builder.add_edge("rewrite_history", "check_cache")

        def after_cache(state: RAGGraphState) -> str:
            return END if state.get("cache_hit", "none") != "none" else "route_and_plan"

        builder.add_conditional_edges(
            "check_cache",
            after_cache,
            {END: END, "route_and_plan": "route_and_plan"},
        )

        def after_router(state: RAGGraphState) -> str:
            return "out_of_scope" if state.get("route") == "out_of_scope" else "retrieve_and_rerank"

        builder.add_conditional_edges(
            "route_and_plan",
            after_router,
            {"out_of_scope": "out_of_scope", "retrieve_and_rerank": "retrieve_and_rerank"},
        )
        builder.add_edge("out_of_scope", END)
        builder.add_edge("retrieve_and_rerank", "grade_evidence")

        def after_grade(state: RAGGraphState) -> str:
            verdict = state.get("verdict", "insufficient")
            retries = int(state.get("retry_count", 0))
            if verdict in ("sufficient", "partial"):
                return "synthesize_cited" if include_synthesis else END
            if retries < self.settings.max_retries:
                return "refine_query"
            return "abstain"

        grade_edges: dict[str, str] = {
            "refine_query": "refine_query",
            "abstain": "abstain",
        }
        if include_synthesis:
            grade_edges["synthesize_cited"] = "synthesize_cited"
        else:
            grade_edges[END] = END

        builder.add_conditional_edges("grade_evidence", after_grade, grade_edges)
        builder.add_edge("refine_query", "retrieve_and_rerank")
        builder.add_edge("abstain", END)

        if include_synthesis:
            builder.add_edge("synthesize_cited", "update_cache")
            builder.add_edge("update_cache", END)

        return builder.compile()

    @staticmethod
    def _build_initial_state(req: ChatRequest) -> RAGGraphState:
        return {
            "raw_query": req.query.strip(),
            "history": [m.model_dump() for m in req.history],
            "use_cache": req.use_cache,
            "user_filters": req.filters.model_dump(exclude_none=True) if req.filters else None,
            "cache_hit": "none",
            "retry_count": 0,
            "trace": [],
        }

    async def run(self, req: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        final_state: RAGGraphState = await self.full_graph.ainvoke(self._build_initial_state(req))
        total_ms = round((time.perf_counter() - t0) * 1000, 1)

        response = ChatResponse(
            answer=final_state.get("answer", ""),
            citations=[Citation.model_validate(c) for c in final_state.get("citations", [])],
            trace=[TraceStep.model_validate(s) for s in final_state.get("trace", [])],
            route=final_state.get("route", "general_corpus"),
            verdict=final_state.get("verdict", "sufficient"),
            cache_hit=final_state.get("cache_hit", "none"),
            total_latency_ms=total_ms,
            model_used=final_state.get("model_used", ""),
        )
        self.observability.log_rag_trace(query=req.query, response=response, mode="advanced")
        return response

    async def stream(self, req: ChatRequest) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield live SSE (event_name, payload) pairs: trace_step -> citations -> token* -> done."""
        t0 = time.perf_counter()
        state: RAGGraphState = self._build_initial_state(req)
        emitted_trace_count = 0

        async for update in self.prepare_graph.astream(state, stream_mode="updates"):
            for _node_name, node_out in update.items():
                if not isinstance(node_out, dict):
                    continue
                state.update(node_out)
                all_trace = list(state.get("trace") or [])
                while emitted_trace_count < len(all_trace):
                    yield "trace_step", all_trace[emitted_trace_count]
                    emitted_trace_count += 1

        citations_raw = list(state.get("citations") or [])
        yield "citations", {"citations": citations_raw}

        # If cache hit, out_of_scope, or abstained, answer is already ready
        if state.get("answer"):
            yield "token", {"text": state["answer"]}
            final_model = state.get("model_used", "")
        else:
            # Stream grounded synthesis live from Gemini 2.5 Flash
            synth_t0 = time.perf_counter()
            chunks = state.get("retrieved_chunks") or []
            user_prompt = build_synthesis_prompt(req.query.strip(), chunks)
            pieces: list[str] = []
            final_model = ""
            async for token, used_model in self.llm.stream_text(
                system=SYNTHESIS_SYSTEM,
                user=user_prompt,
                temperature=0.1,
                max_tokens=2048,
            ):
                final_model = used_model
                pieces.append(token)
                yield "token", {"text": token}

            answer_text = "".join(pieces).strip()
            synth_step = {
                "node": "synthesize_cited",
                "status": "ok",
                "duration_ms": round((time.perf_counter() - synth_t0) * 1000, 1),
                "summary": f"Streamed grounded cited answer via {final_model}",
                "metadata": {"model": final_model, "citations": len(chunks)},
            }
            state["answer"] = answer_text
            state["model_used"] = final_model
            state["trace"] = list(state.get("trace") or []) + [synth_step]
            yield "trace_step", synth_step

            # Store in L1 + L2 semantic cache
            cache_out = await self.nodes.update_cache(state)
            state.update(cache_out)
            all_trace = list(state.get("trace") or [])
            if len(all_trace) > emitted_trace_count + 1:
                yield "trace_step", all_trace[-1]

        total_ms = round((time.perf_counter() - t0) * 1000, 1)
        response = ChatResponse(
            answer=state.get("answer", ""),
            citations=[Citation.model_validate(c) for c in citations_raw],
            trace=[TraceStep.model_validate(s) for s in state.get("trace", [])],
            route=state.get("route", "general_corpus"),
            verdict=state.get("verdict", "sufficient"),
            cache_hit=state.get("cache_hit", "none"),
            total_latency_ms=total_ms,
            model_used=final_model,
        )
        self.observability.log_rag_trace(query=req.query, response=response, mode="advanced_stream")
        yield "done", response.model_dump()
