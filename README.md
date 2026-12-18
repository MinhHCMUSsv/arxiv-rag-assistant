# ArXivMind — Cross-Paper Scientific Research & Benchmark Assistant

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Corrective%20RAG-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid%20Search-DC244C)](https://qdrant.tech/)
[![Docling](https://img.shields.io/badge/Docling-Layout%20%26%20Tables-0F62FE)](https://github.com/DS4SD/docling)
[![Langfuse](https://img.shields.io/badge/Langfuse-v5%20Tracing%20%26%20Eval-000000)](https://langfuse.com/)
[![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Production-grade **Corrective & Agentic RAG** over **45 curated arXiv papers (2022–2025)** across **RAG & Retrieval**, **LLM Agents**, and **Document AI** — built with Docling layout/table parsing, Qdrant Hybrid Search (Dense + BM25 RRF), Jina Cross-Encoder Reranking, 2-Tier Semantic Caching, strict anti-hallucination abstention, and an 80-question 4-stage Ablation Study on a **\$0 Free-Tier** cloud stack.

---

## Architecture

```mermaid
flowchart LR
    A["45 arXiv PDFs"] --> B["Docling (2-Col + 499 Tables)"]
    B --> C["Contextual Chunking (4,417 chunks)"]
    C --> D[("Qdrant Cloud: Jina v3 Dense + BM25")]
    U["React UI (Vercel)"] -- "SSE Stream" --> F["FastAPI + LangGraph (HF Spaces)"]
    F <--> SC[("2-Tier Cache: L1 RAM + L2 Qdrant")]
    F <--> D
    F --> R["Jina Reranker v2"]
    F --> LLM["Groq GPT-OSS (Router/Grader) + Gemini 2.5 Flash"]
    F -. "OTel Traces & Scores" .-> LF["Langfuse Cloud v5"]
```

### Key Engineering Highlights
- **Layout-Aware Ingestion**: Parses 45 two-column PDFs with **Docling** (`DocLayNet` + `TableFormer`), keeping **499 Markdown benchmark tables intact**, section buckets, contextual prefixes, and deterministic `uuid5` incremental upsert (`4,417` advanced chunks vs `5,611` naive `pypdf` chunks).
- **2-Stage Hybrid Retrieval**: **Jina Embeddings v3** (Task LoRA `dim=768`) + local **Qdrant BM25** (<15MB RAM) fused via **RRF** + balanced cross-paper fan-out + **Jina Reranker v2 Multilingual** + **Parent-Table Sibling Expansion**.
- **LangGraph Corrective Flow**: Multi-turn history rewrite → 45-paper router → parallel retrieval → Pydantic evidence grading (max 1 self-corrective retry) → **strict abstention** on out-of-corpus traps + grounded inline citations `[arXiv:ID, Sec., p.X]`.
- **2-Tier Semantic Cache (\$0)**: L1 in-memory `TTLCache` (<5ms exact hit) + L2 Qdrant `semantic_cache` (`cosine >= 0.96`, versioned invalidation).

---

## 4-Stage Ablation Study (`eval/results/ablation_results.json`)

Evaluated on **20 stratified preview questions** (5/category; full 80-Q run pending human audit in `eval/review_sheet.md`), logged to **Langfuse Cloud**. Retrieval columns measure **paper-level** hits; `Fact Cov.` measures **verbatim ground-truth fact/numeric match** (chunk-level `Evidence Hit@5` & `Table-Chunk Hit@5` added for the full 80-Q Gold run):

| Stage | Paper R@5 | Paper MRR@5 | Cross R@5 | Fact Cov. | Cite Prec. | Abstention *(n=5)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1**: Naive Baseline (`pypdf` + Dense) | 87.8% | 86.9% | 63.3% | 44.0% | 73.3% | 20.0% |
| **Stage 2**: + Docling & Contextual (Dense only) | 87.8% | 93.3% | 63.3% | 64.0% | 66.7% | 20.0% |
| **Stage 3**: + Hybrid Search (BM25 RRF) | 87.8% | 91.7% | 63.3% | 62.9% | 53.3% | 60.0% |
| **Stage 4**: **Full ArXivMind (Rerank + LangGraph CRAG)** | **97.8%** | **100.0%** | **93.3%** | **73.8%** | **100.0%** | **100.0%** |

> Objective takeaways & known room for improvement: **Docling + Contextual** boosted verbatim fact/table coverage by **+20.0%**, and **LangGraph CRAG** lifted Cross-Paper Paper-R@5 by **+30.0%** and Abstention on the 5 preview traps (`20% → 100%`). Remaining gaps to optimize on the full 80-Q audit: `Fact Coverage` still has ~26% headroom on multi-page tables, and LLM-Judge `Answer Correctness` (`56.5%`) / `p95 Latency` reflect free-tier fallback variance.

---

## API Endpoints & Roadmap

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` / `/api/papers` / `/api/benchmark` | `GET` | Health & model lineup, searchable 45-paper corpus, live ablation JSON |
| `/api/chat` / `/api/chat/stream` / `/api/chat/compare` | `POST` | Sync CRAG, real-time SSE (`trace_step → citations → token* → done`), Naive vs Advanced compare |

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Repo setup, 45-paper manifest, arXiv downloader, Docling & Naive chunkers, Qdrant ingest | Completed |
| **Phase 2** | FastAPI backend, Qdrant Hybrid + Jina Rerank, 2-Tier Cache, LangGraph CRAG, SSE, Langfuse v5 | Completed |
| **Phase 3** | 80-question benchmark + human review sheet, deterministic metrics, 4-stage Ablation Study | Completed |
| **Phase 4** | React UI (Chat + Clickable Citations + Live Trace, Naive vs Advanced Compare, Benchmark Tab) | Completed |
| **Phase 5** | CI/CD (GitHub Actions + Keepalive), Docker deploy (Vercel + HF Spaces), final 80-Q Gold eval | Pending |

---

## Local Setup (Isolated `.venv`)

```powershell
Copy-Item .env.example .env
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt
.\backend\.venv\Scripts\ruff.exe check .
.\backend\.venv\Scripts\python.exe -m pytest -v
.\backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000

# Frontend (separate terminal)
cd frontend; npm install; npm run dev
```

**Author:** Tang Nhat Minh — AI Engineer (NLP & LLM Systems) · [GitHub](https://github.com/MinhHCMUSsv) · UI design system adapted from [VoltAgent/awesome-design-md](https://github.com/VoltAgent/awesome-design-md) (MIT)
