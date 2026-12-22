# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary:** Technical recruiters, hiring managers, and peer AI/NLP engineers evaluating ArXivMind as a live engineering portfolio demo — inspecting RAG architecture rigor, live execution traces, Naive-vs-CRAG differences, and ablation evidence.
- **Secondary:** AI researchers and students using ArXivMind to query, verify table metrics, and cross-compare the 45 curated arXiv papers (2022–2025).
- When tradeoffs arise, portfolio credibility and transparent engineering proof take priority while keeping the research workflow genuinely usable.

## Product Purpose

ArXivMind is a cross-paper scientific research and benchmark assistant over 45 curated arXiv papers (2022–2025) across **RAG & Retrieval**, **LLM Agents**, and **Document AI**. It exists both to demonstrate production-grade Corrective & Agentic RAG engineering end-to-end and to let users accurately interrogate dense multi-column research papers and benchmark tables.

Success means:
- Evaluators can verify system behavior in seconds via one-click sample prompts, clickable inline citations (`[arXiv:ID, Sec., p.X]`), live LangGraph execution traces, side-by-side Naive vs CRAG comparisons, and transparent 4-stage ablation data.
- Answers stay strictly grounded in retrieved corpus evidence and reliably abstain on out-of-corpus trap questions rather than hallucinating.

## Positioning

Unlike generic single-PDF chat wrappers, ArXivMind combines layout- and table-aware ingestion (**Docling** parsing 499 intact Markdown tables across 45 two-column PDFs), 2-stage hybrid retrieval (**Jina Embeddings v3** + local **Qdrant BM25 RRF** + **Jina Reranker v2** + **Parent-Table Sibling Expansion**), a **LangGraph** self-corrective grading loop (max 1 retry) with strict out-of-corpus abstention, and **2-Tier Semantic Caching** (L1 RAM `TTLCache` + L2 Qdrant) — all instrumented with **Langfuse Cloud** traces and an interactive 4-stage ablation benchmark on a `$0 Free-Tier` cloud stack.

## Operating Context

- **Interface language & bilingual Q&A:** Interface chrome and documentation remain in international technical English, while the Research workflow supports bilingual English and Vietnamese queries against the English arXiv corpus (e.g., Vietnamese questions querying benchmark tables from English papers).
- **Primary workflows (3 views):**
  - **Research (`ChatPage` + `InspectorPanel`):** Multi-turn SSE streaming chat (`trace_step → citations → token* → done`), clickable inline citations, live pipeline trace inspection, 2-tier semantic cache toggle, and curated sample prompts (Table QA, Cross-Paper, Vietnamese → English, Out-of-Corpus Abstention trap).
  - **Compare (`ComparePage`):** Parallel live execution of the same prompt against the Naive Baseline (`pypdf` + Dense Top-5) and ArXivMind CRAG.
  - **Benchmark (`BenchmarkPage`):** 4-stage ablation metrics and charts, searchable/filterable 45-paper corpus catalog, and backend health/model status.
- **Runtime environment:** Frontend served via Vite/React (Vercel target), backend via FastAPI + LangGraph (HF Spaces target), linked directly to the public GitHub repository (`MinhHCMUSsv/arxiv-rag-assistant`).

## Capabilities and Constraints

- **Confirmed API surface:** `GET /api/health`, `/api/papers`, `/api/benchmark`; `POST /api/chat`, `/api/chat/stream`, `/api/chat/compare`.
- **Technical constraints:**
  - Operates on a `$0 Free-Tier` cloud stack (Groq + Gemini 2.5 Flash + Qdrant Cloud + Langfuse Cloud + Vercel + HF Spaces), meaning free-tier latency/fallback variance and occasional API offline or cold-start states must be handled transparently.
  - Corpus is currently fixed to 45 curated arXiv papers (2022–2025).
- **Core domain terminology:** `ArXivMind`, `Abstention` (explicit refusal on out-of-corpus queries), `Parent-Table Sibling Expansion`, `2-Tier Semantic Cache` (`L1 TTLCache` + `L2 Qdrant semantic_cache`), `Stage 1–4 Ablation Study`, `Fact Coverage`, `Paper R@5` / `Paper MRR@5` / `Cross-Paper R@5`.
- **Open / undecided:**
  - Phase 5 items (CI/CD GitHub Actions + keepalive, Docker/Vercel/HF Spaces deployment, and the final 80-question Gold evaluation) are pending.
  - Dynamic corpus expansion (user PDF uploads beyond the 45 curated papers) is not currently committed.
  - Formal accessibility compliance target (e.g., WCAG 2.1 AA) has not yet been established.

## Brand Commitments

- **Name:** `ArXivMind` (header wordmark: `ARXIVMIND`).
- **Attribution:** Authored by Tang Nhat Minh — AI Engineer (NLP & LLM Systems).
- **Voice:** Clear, direct, evidence-first technical English. Never overclaim preview metrics, hide system limitations, or fabricate benchmarks or citations.
- **Existing visual reference:** An incumbent design system document exists at `frontend/DESIGN.md` (untouched by `init`).

## Evidence on Hand

- `eval/results/ablation_results.json` and `eval/results/ablation_details.jsonl` — 4-stage ablation results evaluated on **20 stratified preview questions** (5 per category; Stage 4 preview: 97.8% Paper R@5, 100.0% Paper MRR@5, 93.3% Cross R@5, 73.8% Fact Coverage, 100.0% Citation Precision, 100.0% Abstention on n=5 traps).
- `eval/golden_dataset.jsonl` and `eval/review_sheet.md` — 80-question benchmark dataset and human audit sheet; the full 80-question Gold run is **pending human audit** and must never be misrepresented as already completed.
- `data/corpus_metadata.json`, `data/parsed/docling/`, `data/parsed/pypdf/` — 45 curated arXiv papers (499 Docling Markdown tables; 4,417 advanced chunks vs 5,611 naive chunks).
- `frontend/src/lib/samplePrompts.ts` — verified demo prompts spanning Table QA, Cross-Paper synthesis, Vietnamese-to-English querying, and Out-of-Corpus abstention traps.
- **Absences not to fabricate:** No customer testimonials, no paid plans/pricing, no completed 80-question Gold final scores, and no enterprise uptime/SLA guarantees.

## Product Principles

1. **Evidence over assertion:** Ground every answer and product claim in inspectable proof — clickable arXiv citations, live pipeline traces, side-by-side Naive vs CRAG outputs, and real ablation data.
2. **Honest boundaries:** Abstain explicitly on out-of-corpus questions, distinguish 20-question preview results from the pending 80-question Gold audit, and surface free-tier or offline states truthfully.
3. **Evaluator legibility with real utility:** Let technical reviewers verify engineering depth in one click while keeping the workspace genuinely useful for cross-paper scientific research.
4. **English interface, bilingual research reach:** Keep UI labels and technical terminology in clear English while supporting Vietnamese and English research queries seamlessly.
