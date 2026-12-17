"""Modular async LangGraph nodes for ArXivMind Corrective & Agentic RAG."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from backend.app.config import Settings
from backend.app.rag.corpus_catalog import build_compact_catalog_prompt, get_valid_arxiv_ids
from backend.app.rag.graph_state import RAGGraphState
from backend.app.rag.naive_pipeline import chunks_to_citations
from backend.app.schemas.chat import EvidenceGradeOutput, RoutePlanOutput, SearchFilters
from backend.app.services.embeddings import EmbeddingService
from backend.app.services.llm_router import LLMRouter
from backend.app.services.reranker import JinaReranker
from backend.app.services.vector_store import VectorStoreService

HISTORY_REWRITE_SYSTEM = (
    "Rewrite the user's latest follow-up question into a completely self-contained standalone search query "
    "using the conversation history. Preserve paper names, arXiv IDs, dataset names, and the user's language. "
    "Output ONLY the rewritten standalone query, nothing else."
)

ROUTER_SYSTEM_TEMPLATE = """You are the query router and retrieval planner for ArXivMind, a scientific research assistant over EXACTLY 45 curated arXiv papers (RAG & Retrieval, LLM Agents, Document AI & Long-Context).

Curated 45-Paper Corpus:
{catalog}

Rules:
1. Classify `route`:
   - `single_paper`: asks about 1 specific paper in the 45-paper corpus.
   - `cross_paper`: compares, contrasts, or synthesizes 2-4 specific papers in the corpus.
   - `general_corpus`: asks a broad research question spanning the corpus without naming specific papers (or asks about papers that might be referenced/compared in corpus benchmarks).
   - `out_of_scope`: non-scientific chitchat (weather, cooking, jokes, general coding unrelated to these AI/NLP papers).
2. `target_arxiv_ids`: ONLY include exact arXiv IDs from the 45-paper list above! If the user asks about a paper NOT in the list (e.g., DeepSeek-R1, Mamba-2, Search-R1), leave `target_arxiv_ids` empty and set `route="general_corpus"` so retrieval + evidence grading can verify and safely abstain.
3. `section_buckets`: optionally pick from ["abstract","introduction","method","experiments","limitations","conclusion"] ONLY if the user explicitly asks for that part (e.g., limitations, benchmark numbers -> experiments). Leave empty if unsure.
4. `prefer_tables`: set true if the question asks for exact benchmark numbers, scores, comparisons, or metrics.
5. `sub_queries`: 1 to 3 concise English search queries optimized for Hybrid (BM25 + Dense) retrieval on English arXiv papers (even if the user wrote in Vietnamese, translate search sub-queries to precise English technical terms!)."""

GRADER_SYSTEM = """You are a calibrated scientific Evidence Grader for Corrective RAG over a 45-paper arXiv corpus.
Evaluate whether the retrieved arXiv chunks contain grounded evidence to answer the user's question WITHOUT outside pretraining knowledge.

Decision Rules:
- `sufficient`: The retrieved chunks directly cover the target paper(s), method(s), or benchmark table/numbers requested by the user.
- `partial`: The retrieved chunks are clearly from the requested corpus paper(s) and address the core topic/method/comparison, even if some sub-detail or one secondary column is absent. Return `partial` so the grounded synthesizer answers strictly what IS present and notes any gap.
- `insufficient`: Use when the SPECIFIC target paper, model, or benchmark asked by the user is NOT present in the retrieved chunks (e.g., asking about an out-of-corpus paper like DeepSeek-R1/Mamba-2/Search-R1, OR asking for a benchmark/language/hardware like VMLU, SQuAD 2.0, Rust, Android, or H200 GPU that the paper never evaluated). Do NOT return `partial` for an unreported benchmark or missing paper!
- Keep `reasoning` concise (1 sentence)."""

SYNTHESIS_SYSTEM = """You are ArXivMind, a rigorous scientific research assistant.
Answer the user's question STRICTLY and EXCLUSIVELY from the provided Evidence Blocks extracted from our 45-paper arXiv corpus.

Strict Rules:
1. GROUNDING ONLY: Never use outside pretraining knowledge to fill in missing metrics, papers, or claims. If a requested number or paper is absent from the evidence, explicitly state that it is not reported in the retrieved corpus excerpts.
2. INLINE CITATIONS: Cite every factual claim and table number inline using exact format `[arXiv:XXXX.XXXXX, Sec. <section>, p.<page>]` (matching the Evidence Block headers).
3. STRUCTURED OUTPUT: When comparing 2+ papers or reporting benchmark scores, present a clean Markdown comparison table followed by concise key takeaways.
4. Preserve exact benchmark names, method names, and numeric values verbatim from the Evidence Blocks."""

VIETNAMESE_DIACRITICS_RE = (
    "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    "ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ"
)


def detect_response_language_directive(query: str) -> str:
    if any(ch in VIETNAMESE_DIACRITICS_RE for ch in query):
        return "Respond in Vietnamese, while keeping English technical terms, algorithm names, dataset names, numbers, and [arXiv:ID] citations verbatim."
    return "Respond strictly in English."


def _compact_table_for_grader(table_md: str, query: str, max_chars: int = 2200) -> str:
    """Keep multi-row headers + trailing rows (paper's own model) + highest-overlap rows."""
    if len(table_md) <= max_chars:
        return table_md
    lines = [ln for ln in table_md.splitlines() if ln.strip()]
    if len(lines) <= 8:
        return table_md[:max_chars]

    keywords = {
        w.lower()
        for w in query.replace("-", " ").replace("?", "").replace(",", "").split()
        if len(w) >= 3 and w.lower() not in {"what", "are", "the", "and", "for", "with", "from", "scores", "score"}
    }
    header = lines[:4]  # Preserve 2-row headers (e.g. Task group + Dataset columns)
    body = lines[4:]

    # Score each body row by how many distinct query keywords it matches; prioritize trailing rows (paper's method)
    scored: list[tuple[int, int, str]] = []
    for idx, row in enumerate(body):
        low = row.lower()
        hits = sum(1 for kw in keywords if kw in low)
        is_tail = 1 if idx >= len(body) - 8 else 0
        scored.append((hits + is_tail * 2, idx, row))

    picked_idx: set[int] = set()
    budget = max_chars - sum(len(h) + 1 for h in header)
    for _prio, idx, row in sorted(scored, key=lambda x: (-x[0], -x[1])):
        if len(row) + 1 <= budget:
            picked_idx.add(idx)
            budget -= len(row) + 1

    ordered_body = [body[i] for i in sorted(picked_idx)]
    return "\n".join(header + ordered_body)


def _step(
    node: str,
    t0: float,
    summary: str,
    *,
    status: str = "ok",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "node": node,
        "status": status,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
        "summary": summary,
        "metadata": metadata or {},
    }


def build_synthesis_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        aid = ch.get("arxiv_id", "unknown")
        short_name = ch.get("short_name", aid)
        year = ch.get("year", "")
        sec = ch.get("section", "Unknown")
        p_start = ch.get("page_start", "?")
        p_end = ch.get("page_end", p_start)
        page_str = f"p.{p_start}" if p_start == p_end else f"pp.{p_start}-{p_end}"
        ctype = ch.get("chunk_type", "text")
        caption = ch.get("table_caption", "")
        body = ch.get("raw_text") or ch.get("contextual_text") or ""
        header = f"[Evidence {idx}] {short_name} ({year}) | arXiv:{aid} | Sec. {sec} | {page_str} | type={ctype}"
        if caption:
            header += f"\nCaption: {caption}"
        blocks.append(f"{header}\n{body}")
    joined = "\n\n---\n\n".join(blocks)
    lang_rule = detect_response_language_directive(query)
    return f"Evidence Blocks:\n\n{joined}\n\nUser Question: {query}\n\nLanguage Requirement: {lang_rule}"


class RAGGraphNodes:
    """Dependency-injected node implementations for LangGraph StateGraph."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMRouter,
        embeddings: EmbeddingService,
        vector_store: VectorStoreService,
        reranker: JinaReranker,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.reranker = reranker
        self._valid_ids = get_valid_arxiv_ids()
        self._router_system = ROUTER_SYSTEM_TEMPLATE.format(catalog=build_compact_catalog_prompt())

    async def rewrite_history(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_query = state["raw_query"].strip()
        history = state.get("history") or []
        trace = list(state.get("trace") or [])

        if not history:
            trace.append(_step("rewrite_history", t0, "Single-turn query (no rewrite needed)", status="skipped"))
            return {"standalone_query": raw_query, "trace": trace}

        hist_lines = [f"{m['role'].upper()}: {m['content'][:400]}" for m in history[-6:]]
        hist_block = "\n".join(hist_lines)
        user_prompt = f"Conversation History:\n{hist_block}\n\nLatest Question: {raw_query}"
        try:
            rewritten, used = await self.llm.generate_text(
                system=HISTORY_REWRITE_SYSTEM,
                user=user_prompt,
                temperature=0.0,
                max_tokens=160,
                prefer_groq=True,
            )
            standalone = rewritten.strip().strip('"') or raw_query
            trace.append(
                _step(
                    "rewrite_history",
                    t0,
                    f"Rewrote follow-up query via {used}",
                    metadata={"standalone_query": standalone},
                )
            )
            return {"standalone_query": standalone, "trace": trace}
        except Exception as exc:
            trace.append(
                _step("rewrite_history", t0, f"Rewrite fallback to raw query ({exc})", status="fallback")
            )
            return {"standalone_query": raw_query, "trace": trace}

    async def check_cache(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        query = state.get("standalone_query") or state["raw_query"]

        if not state.get("use_cache", True) or state.get("user_filters"):
            trace.append(_step("check_cache", t0, "Cache bypassed (disabled or custom filters)", status="skipped"))
            return {"cache_hit": "none", "trace": trace}

        # L1: In-memory exact cache (<1ms, 0 API calls)
        l1_hit = self.vector_store.check_l1_cache(query)
        if l1_hit is not None:
            trace.append(_step("check_cache", t0, "L1 RAM exact cache hit (<5ms)", metadata={"tier": "L1"}))
            return {
                "cache_hit": "L1",
                "cached_payload": l1_hit,
                "answer": l1_hit["answer"],
                "citations": l1_hit.get("citations", []),
                "route": l1_hit.get("route", "general_corpus"),
                "verdict": l1_hit.get("verdict", "sufficient"),
                "model_used": f"cache:L1 ({l1_hit.get('model_used', '')})",
                "trace": trace,
            }

        # L2: Qdrant semantic cache (cosine >= 0.96)
        q_vec = await self.embeddings.embed_query_dense(query)
        l2_hit = await self.vector_store.check_l2_cache(q_vec)
        if l2_hit is not None:
            sim = round(float(l2_hit.get("cache_similarity", 0.96)), 4)
            trace.append(
                _step(
                    "check_cache",
                    t0,
                    f"L2 Qdrant semantic cache hit (sim={sim})",
                    metadata={"tier": "L2", "similarity": sim},
                )
            )
            return {
                "cache_hit": "L2",
                "query_dense_vector": q_vec,
                "cached_payload": l2_hit,
                "answer": l2_hit["answer"],
                "citations": l2_hit.get("citations", []),
                "route": l2_hit.get("route", "general_corpus"),
                "verdict": l2_hit.get("verdict", "sufficient"),
                "model_used": f"cache:L2 ({l2_hit.get('model_used', '')})",
                "trace": trace,
            }

        trace.append(_step("check_cache", t0, "Cache miss (L1 & L2)"))
        return {"cache_hit": "none", "query_dense_vector": q_vec, "trace": trace}

    async def route_and_plan(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        query = state.get("standalone_query") or state["raw_query"]

        plan, used_model = await self.llm.structured_json(
            system=self._router_system,
            user=f"User Query: {query}",
            schema=RoutePlanOutput,
            prefer_small=False,  # Use openai/gpt-oss-120b for accurate paper ID & decomposition
        )

        # Strictly sanitize target_arxiv_ids against our verified 45-paper manifest
        valid_targets = [aid for aid in plan.target_arxiv_ids if aid in self._valid_ids]
        valid_buckets = [
            b
            for b in plan.section_buckets
            if b in {"abstract", "introduction", "related_work", "method", "experiments", "limitations", "conclusion"}
        ]
        sub_queries = [sq.strip() for sq in plan.sub_queries if sq.strip()][:3] or [query]

        route = plan.route
        if route in ("single_paper", "cross_paper") and not valid_targets:
            route = "general_corpus"

        trace.append(
            _step(
                "route_and_plan",
                t0,
                f"Route={route} | targets={valid_targets or 'all'} | sub_queries={len(sub_queries)}",
                metadata={
                    "route": route,
                    "target_arxiv_ids": valid_targets,
                    "section_buckets": valid_buckets,
                    "prefer_tables": plan.prefer_tables,
                    "sub_queries": sub_queries,
                    "model": used_model,
                },
            )
        )
        return {
            "route": route,
            "target_arxiv_ids": valid_targets,
            "section_buckets": valid_buckets,
            "prefer_tables": plan.prefer_tables,
            "sub_queries": sub_queries,
            "retry_count": 0,
            "trace": trace,
        }

    async def retrieve_and_rerank(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        standalone = state.get("standalone_query") or state["raw_query"]
        route = state.get("route", "general_corpus")
        targets = list(state.get("target_arxiv_ids") or [])
        section_buckets = list(state.get("section_buckets") or [])
        prefer_tables = bool(state.get("prefer_tables", False))
        sub_queries = list(state.get("sub_queries") or [standalone])
        retry_count = int(state.get("retry_count", 0))
        user_filters_raw = state.get("user_filters")

        base_user_filter = SearchFilters.model_validate(user_filters_raw) if user_filters_raw else None

        # Build (query_text, paper_ids) specs first, then embed ALL dense queries in ONE batched API call!
        query_specs: list[tuple[str, list[str] | None]] = []
        strict_meta = retry_count == 0
        if route == "cross_paper" and len(targets) >= 2:
            for idx, aid in enumerate(targets):
                q_for_paper = sub_queries[idx] if idx < len(sub_queries) else standalone
                query_specs.append((q_for_paper, [aid]))
        else:
            paper_scope = targets if targets else None
            for sq in sub_queries:
                query_specs.append((sq, paper_scope))

        unique_q_texts = list(dict.fromkeys(q for q, _ in query_specs))
        if hasattr(self.embeddings, "embed_queries_dense_batch"):
            dense_list = await self.embeddings.embed_queries_dense_batch(unique_q_texts)
            sparse_list = await asyncio.gather(*(self.embeddings.embed_query_sparse(q) for q in unique_q_texts))
            embed_map = {
                q: (d, sp[0], sp[1]) for q, d, sp in zip(unique_q_texts, dense_list, sparse_list, strict=True)
            }
        else:
            hyb_list = await asyncio.gather(*(self.embeddings.embed_query_hybrid(q) for q in unique_q_texts))
            embed_map = dict(zip(unique_q_texts, hyb_list, strict=True))

        async def _hybrid_one(q_text: str, paper_ids: list[str] | None) -> list[dict[str, Any]]:
            dense, sp_idx, sp_val = embed_map[q_text]
            base_filter = SearchFilters(
                arxiv_ids=paper_ids or (base_user_filter.arxiv_ids if base_user_filter else None),
                categories=base_user_filter.categories if base_user_filter else None,
                section_buckets=(section_buckets if strict_meta and section_buckets else None)
                or (base_user_filter.section_buckets if base_user_filter else None),
                chunk_type=(base_user_filter.chunk_type if base_user_filter else None),
                year_min=base_user_filter.year_min if base_user_filter else None,
                year_max=base_user_filter.year_max if base_user_filter else None,
            )
            hits = await self.vector_store.search_hybrid(
                dense_vector=dense,
                sparse_indices=sp_idx,
                sparse_values=sp_val,
                limit=16,
                filters=base_filter,
            )
            if strict_meta and prefer_tables and not (base_user_filter and base_user_filter.chunk_type):
                table_filter = SearchFilters(
                    arxiv_ids=base_filter.arxiv_ids,
                    categories=base_filter.categories,
                    chunk_type="table",
                    year_min=base_filter.year_min,
                    year_max=base_filter.year_max,
                )
                table_hits = await self.vector_store.search_hybrid(
                    dense_vector=dense,
                    sparse_indices=sp_idx,
                    sparse_values=sp_val,
                    limit=8,
                    filters=table_filter,
                )
                hits = table_hits + hits

            if strict_meta and len(hits) < 4 and section_buckets:
                relaxed = SearchFilters(
                    arxiv_ids=base_filter.arxiv_ids,
                    categories=base_filter.categories,
                    year_min=base_filter.year_min,
                    year_max=base_filter.year_max,
                )
                hits = await self.vector_store.search_hybrid(
                    dense_vector=dense,
                    sparse_indices=sp_idx,
                    sparse_values=sp_val,
                    limit=18,
                    filters=relaxed,
                )
            return hits

        batch_results = await asyncio.gather(*(_hybrid_one(q, pids) for q, pids in query_specs))

        # Deduplicate preserving best RRF score per point_id
        merged: dict[str, dict[str, Any]] = {}
        for hits in batch_results:
            for ch in hits:
                pid = str(ch.get("point_id", ""))
                if pid not in merged or ch.get("score", 0.0) > merged[pid].get("score", 0.0):
                    merged[pid] = ch

        candidates = sorted(merged.values(), key=lambda x: x.get("score", 0.0), reverse=True)[:25]
        top_n = 8 if route == "cross_paper" else 6
        rerank_pool = min(len(candidates), 12 if (route == "cross_paper" or prefer_tables) else top_n)
        rerank_query = " ; ".join(sub_queries) if sub_queries else standalone
        reranked, used_reranker = await self.reranker.rerank(
            query=rerank_query,
            chunks=candidates,
            top_n=rerank_pool,
        )

        # Guarantee balanced representation across target papers (cross-paper) or table chunks (table QA)
        if route == "cross_paper" and len(targets) >= 2 and len(reranked) > top_n:
            balanced: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            per_paper_min = max(2, top_n // len(targets))
            for aid in targets:
                paper_chunks = [c for c in reranked if c.get("arxiv_id") == aid][:per_paper_min]
                for pc in paper_chunks:
                    pid = str(pc.get("point_id", ""))
                    if pid not in seen_ids:
                        balanced.append(pc)
                        seen_ids.add(pid)
            for c in reranked:
                if len(balanced) >= top_n:
                    break
                pid = str(c.get("point_id", ""))
                if pid not in seen_ids:
                    balanced.append(c)
                    seen_ids.add(pid)
            reranked = balanced[:top_n]
        elif prefer_tables and len(reranked) > top_n:
            tables = [c for c in reranked if c.get("chunk_type") == "table"][:3]
            seen_ids = {str(c.get("point_id", "")) for c in tables}
            rest = [c for c in reranked if str(c.get("point_id", "")) not in seen_ids]
            reranked = (tables + rest)[:top_n]
        else:
            reranked = reranked[:top_n]

        # Parent-Table Sibling Expansion: stitch multi-part split tables on the same (arxiv_id, page)
        if hasattr(self.vector_store, "fetch_table_siblings"):
            expanded: list[dict[str, Any]] = []
            stitched_pages: set[tuple[str, int]] = set()
            for ch in reranked:
                if ch.get("chunk_type") == "table":
                    key = (str(ch.get("arxiv_id", "")), int(ch.get("page_start", 1) or 1))
                    if key in stitched_pages:
                        continue
                    stitched_pages.add(key)
                    siblings = await self.vector_store.fetch_table_siblings(key[0], key[1])
                    if len(siblings) > 1:
                        merged_chunk = dict(ch)
                        parts = [str(siblings[0].get("raw_text", ""))]
                        for sib in siblings[1:]:
                            sib_lines = str(sib.get("raw_text", "")).splitlines()
                            # Drop repeated 2-line markdown header from subsequent split parts
                            parts.append("\n".join(sib_lines[2:]) if len(sib_lines) > 2 else "\n".join(sib_lines))
                        merged_chunk["raw_text"] = "\n".join(parts)
                        expanded.append(merged_chunk)
                        continue
                expanded.append(ch)
            reranked = expanded

        citations = [c.model_dump() for c in chunks_to_citations(reranked)]
        table_count = sum(1 for c in reranked if c.get("chunk_type") == "table")
        papers_hit = sorted({str(c.get("arxiv_id", "")) for c in reranked})

        trace.append(
            _step(
                "retrieve_and_rerank",
                t0,
                f"Hybrid RRF ({len(candidates)} uniq) -> {'Jina Rerank' if used_reranker else 'RRF fallback'} Top-{len(reranked)} ({table_count} tables)",
                status="ok" if used_reranker else "fallback",
                metadata={
                    "candidates": len(candidates),
                    "selected": len(reranked),
                    "tables_selected": table_count,
                    "papers_hit": papers_hit,
                    "used_reranker": used_reranker,
                    "attempt": retry_count + 1,
                },
            )
        )
        return {
            "retrieved_chunks": reranked,
            "citations": citations,
            "used_reranker": used_reranker,
            "trace": trace,
        }

    async def grade_evidence(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        query = state.get("standalone_query") or state["raw_query"]
        chunks = state.get("retrieved_chunks") or []
        retry_count = int(state.get("retry_count", 0))

        if not chunks:
            trace.append(_step("grade_evidence", t0, "No chunks retrieved -> insufficient", status="abstain"))
            return {
                "verdict": "insufficient",
                "relevance_score": 0.0,
                "missing_info": "No relevant passages were retrieved from the 45-paper corpus.",
                "trace": trace,
            }

        # Compact evidence for Grader: project matching+bottom rows for big tables, keep prompt <1.5k tokens
        snippet_lines: list[str] = []
        for i, c in enumerate(chunks, start=1):
            ctype = c.get("chunk_type", "text")
            caption = f" | Caption: {c.get('table_caption')}" if c.get("table_caption") else ""
            raw_body = str(c.get("raw_text", ""))
            body = _compact_table_for_grader(raw_body, query, max_chars=1500) if ctype == "table" else raw_body[:600]
            snippet_lines.append(
                f"[{i}] {c.get('short_name')} (arXiv:{c.get('arxiv_id')}, {c.get('section')}, {ctype}{caption}):\n{body}"
            )
        compact_evidence = "\n\n---\n\n".join(snippet_lines)
        use_small_grader = not (bool(state.get("prefer_tables")) or state.get("route") == "cross_paper")
        grade, used_model = await self.llm.structured_json(
            system=GRADER_SYSTEM,
            user=f"User Question: {query}\n\nRetrieved Evidence Snippets:\n{compact_evidence}",
            schema=EvidenceGradeOutput,
            prefer_small=use_small_grader,  # Use 120B for complex table/cross-paper grading; 20B for fast checks
        )

        # Allow partial evidence to proceed on final pass; trigger retry/abstain on insufficient
        step_status = "ok"
        if grade.verdict == "insufficient":
            step_status = "retry" if retry_count < self.settings.max_retries else "abstain"

        trace.append(
            _step(
                "grade_evidence",
                t0,
                f"Verdict={grade.verdict} (score={grade.relevance_score:.2f}) via {used_model}",
                status=step_status,
                metadata={
                    "verdict": grade.verdict,
                    "relevance_score": grade.relevance_score,
                    "missing_info": grade.missing_info,
                    "refined_query": grade.refined_query,
                    "reasoning": grade.reasoning,
                },
            )
        )
        updates: dict[str, Any] = {
            "verdict": grade.verdict,
            "relevance_score": grade.relevance_score,
            "missing_info": grade.missing_info or grade.reasoning,
            "trace": trace,
        }
        if grade.refined_query.strip():
            updates["sub_queries"] = [grade.refined_query.strip()]
        return updates

    async def refine_query(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        next_retry = int(state.get("retry_count", 0)) + 1
        refined = state.get("sub_queries") or [state.get("standalone_query") or state["raw_query"]]

        trace.append(
            _step(
                "refine_query",
                t0,
                f"Self-corrective retry #{next_retry} with broadened filters: {refined[0][:80]}",
                status="retry",
                metadata={"retry_count": next_retry, "refined_queries": refined},
            )
        )
        return {
            "retry_count": next_retry,
            "section_buckets": [],
            "prefer_tables": False,
            "sub_queries": refined,
            "trace": trace,
        }

    async def synthesize_cited(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        query = state["raw_query"]
        chunks = state.get("retrieved_chunks") or []

        user_prompt = build_synthesis_prompt(query, chunks)
        answer, used_model = await self.llm.generate_text(
            system=SYNTHESIS_SYSTEM,
            user=user_prompt,
            temperature=0.1,
            max_tokens=2048,
        )
        trace.append(
            _step(
                "synthesize_cited",
                t0,
                f"Generated grounded cited answer via {used_model}",
                metadata={"model": used_model, "citations": len(chunks)},
            )
        )
        return {"answer": answer, "model_used": used_model, "trace": trace}

    async def abstain(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        chunks = state.get("retrieved_chunks") or []
        checked_papers = sorted({f"{c.get('short_name')} (arXiv:{c.get('arxiv_id')})" for c in chunks})
        reason = state.get("missing_info") or "The retrieved passages do not contain enough grounded evidence."

        checked_str = ", ".join(checked_papers[:5]) if checked_papers else "none matched closely"
        answer = (
            "**Insufficient Evidence in Corpus (Abstention)**\n\n"
            "I cannot provide a verified answer from our curated **45-paper arXiv corpus** "
            "(RAG & Retrieval, LLM Agents, Document AI) without risking hallucination.\n\n"
            f"- **Reason:** {reason}\n"
            f"- **Closest corpus papers checked:** {checked_str}\n\n"
            "Try rephrasing with one of the 45 papers in the Corpus tab, or verify whether the requested paper/metric is included."
        )
        trace.append(_step("abstain", t0, "Abstained safely to prevent hallucination", status="abstain"))
        return {
            "answer": answer,
            "verdict": "insufficient",
            "model_used": "guardrail:abstention",
            "trace": trace,
        }

    async def out_of_scope(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        answer = (
            "**Out of Scope**\n\n"
            "ArXivMind is specialized for cross-paper scientific research across **45 curated arXiv papers (2022–2025)** "
            "covering:\n"
            "1. **RAG & Retrieval** *(Self-RAG, CRAG, RAPTOR, GraphRAG, HippoRAG 1/2, LightRAG, RAGAS, BGE-M3...)*\n"
            "2. **LLM Agents & Reasoning** *(ReAct, Reflexion, Toolformer, MetaGPT, AutoGen, SWE-agent, OSWorld...)*\n"
            "3. **Document AI & Long-Context** *(Docling, MinerU, SmolDocling, ColPali, OmniDocBench, RULER, LongBench v2...)*\n\n"
            "Please ask a research, methodology, or benchmark comparison question within these domains."
        )
        trace.append(_step("out_of_scope", t0, "Query routed as out-of-scope", status="abstain"))
        return {
            "answer": answer,
            "citations": [],
            "verdict": "out_of_scope",
            "model_used": "guardrail:router",
            "trace": trace,
        }

    async def update_cache(self, state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.get("trace") or [])
        if (
            state.get("use_cache", True)
            and state.get("cache_hit") == "none"
            and not state.get("user_filters")
            and state.get("verdict") in ("sufficient", "partial")
            and state.get("answer")
        ):
            query = state.get("standalone_query") or state["raw_query"]
            q_vec = state.get("query_dense_vector")
            if q_vec is None:
                try:
                    q_vec = await self.embeddings.embed_query_dense(query)
                except Exception:
                    q_vec = None
            await self.vector_store.store_cache(
                query=query,
                query_vector=q_vec,
                answer=state["answer"],
                citations=list(state.get("citations") or []),
                route=state.get("route", "general_corpus"),
                verdict=state.get("verdict", "sufficient"),
                model_used=state.get("model_used", ""),
            )
            trace.append(_step("update_cache", t0, "Stored verified answer in L1 + L2 Semantic Cache"))
        else:
            trace.append(_step("update_cache", t0, "Skipped cache write", status="skipped"))
        return {"trace": trace}
