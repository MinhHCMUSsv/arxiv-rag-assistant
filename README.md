# ArXivMind — Cross-Paper Scientific Research & Benchmark Assistant

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Corrective%20RAG-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid%20Search-DC244C)](https://qdrant.tech/)
[![Docling](https://img.shields.io/badge/Docling-Layout%20%26%20Tables-0F62FE)](https://github.com/DS4SD/docling)
[![Langfuse](https://img.shields.io/badge/Langfuse-Tracing%20%26%20Eval-000000)](https://langfuse.com/)
[![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Production-grade **Corrective & Agentic RAG** over **45 curated arXiv papers (2022–2025)** across **RAG & Retrieval**, **LLM Agents**, and **Document AI** — built with Docling layout/table parsing, Qdrant Hybrid Search (Dense + BM25 RRF), Jina Cross-Encoder Reranking, 2-Tier Semantic Caching, strict anti-hallucination abstention, and an 80-question Ablation Study on a **\$0 Free-Tier** cloud stack.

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
    F -. "Traces & Evals" .-> LF["Langfuse Cloud"]
```

### Key Engineering Highlights
- **Layout-Aware Ingestion**: Parses 45 two-column PDFs with **Docling**, keeping **499 Markdown benchmark tables intact**, section buckets (`method`, `experiments`, `limitations`), contextual prefixes, and deterministic `uuid5` incremental upsert (`4,417` advanced chunks vs `5,611` naive `pypdf` chunks).
- **2-Stage Hybrid Retrieval**: **Jina Embeddings v3** (Task LoRA `retrieval.passage` / `retrieval.query`, `dim=768`) + local **Qdrant BM25** (<15MB RAM) fused via Qdrant **RRF** + dynamic metadata filters + **Jina Reranker v2 Multilingual**.
- **LangGraph Corrective Flow**: Multi-turn history rewrite → 45-paper aware router & balanced cross-paper fan-out → parallel hybrid retrieval → Pydantic evidence grading (`openai/gpt-oss-20b`, max 1 self-corrective retry) → **strict abstention** on out-of-corpus traps + inline citations `[arXiv:ID, Sec., p.X]` via **Gemini 2.5 Flash**.
- **2-Tier Semantic Cache (\$0)**: L1 in-memory `TTLCache` (<5ms exact hit) + L2 Qdrant `semantic_cache` (`cosine >= 0.96`, versioned invalidation, <250ms paraphrase hits).

---

## API Endpoints & Roadmap

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | `GET` | Qdrant connectivity, collection point counts, active model lineup |
| `/api/papers` | `GET` | Searchable 45-paper corpus catalog (`category`, `year`, `q` filters) |
| `/api/chat` | `POST` | Synchronous LangGraph Corrective RAG with citations & trace |
| `/api/chat/stream` | `POST` | Real-time SSE stream (`trace_step` → `citations` → `token*` → `done`) |
| `/api/chat/compare` | `POST` | Parallel side-by-side **Naive Baseline** vs **Advanced CRAG** comparison |
| `/api/benchmark` | `GET` | Reproducible 4-stage Ablation Study results (Phase 3) |

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Repo setup, 45-paper manifest, arXiv downloader, Docling & Naive chunkers, Qdrant ingest, unit tests | Completed |
| **Phase 2** | FastAPI backend, Qdrant Hybrid + Jina Rerank, 2-Tier Cache, LangGraph CRAG, SSE streaming, Langfuse tracing | Completed |
| **Phase 3** | 80-question Golden Benchmark (Single, Table, Cross-Paper, Unanswerable) & 4-stage Ablation Study | Pending |
| **Phase 4** | React UI (Chat + Clickable Citations + Live Trace, Naive vs Advanced Compare, Benchmark & Corpus Explorer) | Pending |
| **Phase 5** | CI/CD (GitHub Actions + Keepalive), Docker deploy (Vercel + HF Spaces), final benchmark publish | Pending |

---

## Local Setup (Isolated `.venv`)

> All Python dependencies stay strictly inside isolated virtual environments (`backend/.venv` and `ingestion/.venv`).

```powershell
# 1. Configure free-tier API keys
Copy-Item .env.example .env

# 2. Install lightweight backend runtime + dev tools inside backend/.venv
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt

# 3. Verify lint & unit/contract tests (13 tests)
.\backend\.venv\Scripts\ruff.exe check .
.\backend\.venv\Scripts\python.exe -m pytest -v

# 4. Run FastAPI server locally
.\backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```

---

## Author

**Tang Nhat Minh** — AI Engineer (NLP & LLM Systems) · [GitHub](https://github.com/MinhHCMUSsv)
