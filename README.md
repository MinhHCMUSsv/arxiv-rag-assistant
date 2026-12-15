# ArXivMind — Cross-Paper Scientific Research & Benchmark Assistant

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Corrective%20RAG-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid%20Search-DC244C)](https://qdrant.tech/)
[![Docling](https://img.shields.io/badge/Docling-Layout%20%26%20Tables-0F62FE)](https://github.com/DS4SD/docling)
[![Langfuse](https://img.shields.io/badge/Langfuse-Tracing%20%26%20Eval-000000)](https://langfuse.com/)
[![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Production-grade **Corrective & Agentic RAG** over **45 curated arXiv papers (2022–2025)** across **RAG & Retrieval**, **LLM Agents**, and **Document AI** — built with layout-aware PDF parsing, Hybrid Search (Dense + BM25 RRF), Cross-Encoder Reranking, 2-Tier Semantic Caching, strict anti-hallucination abstention, and an 80-question Ablation Study on a **\$0 Free-Tier** cloud architecture.

---

## Architecture

```mermaid
flowchart LR
    A["45 arXiv PDFs"] --> B["Docling Parser (2-Col + Tables + Sections)"]
    B --> C["Contextual Chunking + Hash UUID"]
    C --> D[("Qdrant Cloud: Dense + BM25 Sparse")]
    U["React UI (Vercel)"] -- "SSE Stream" --> F["FastAPI + LangGraph (HF Spaces)"]
    F <--> SC[("2-Tier Cache: L1 RAM + L2 Qdrant")]
    F <--> D
    F --> R["Jina Reranker v2"]
    F --> LLM["Groq (Router/Grader) + Gemini Flash (Citations)"]
    F -. "Traces & Evals" .-> LF["Langfuse Cloud"]
```

### Key Engineering Highlights
- **Layout-Aware Ingestion**: Parses 2-column scientific PDFs with **Docling**, preserving intact Markdown benchmark tables and section hierarchies (`Method`, `Experiments`, `Limitations`) with contextual prefixes and deterministic `uuid5` incremental upsert.
- **2-Stage Hybrid Retrieval**: Qdrant **Dense + BM25 Sparse (RRF)** + dynamic metadata filters (`arxiv_id`, `year`, `section`, `chunk_type`) followed by **Jina Cross-Encoder Reranker v2**.
- **LangGraph Corrective Flow**: Multi-turn history rewriting → query routing & cross-paper decomposition → parallel retrieval → Pydantic evidence grading (max 1 self-corrective retry) → **strict abstention** on out-of-corpus traps + inline citations `[arXiv:ID, Sec., p.X]`.
- **2-Tier Semantic Cache (\$0)**: L1 in-memory `TTLCache` (<5ms exact match) + L2 Qdrant `semantic_cache` collection (`cosine >= 0.96`, versioned invalidation, <250ms paraphrase hits).

---

## Project Roadmap & Status

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Repo setup, 45-paper manifest, resumable arXiv downloader, Docling & Naive chunkers, Qdrant incremental ingest, unit tests | Completed |
| **Phase 2** | FastAPI backend, Qdrant Hybrid + Jina Rerank, 2-Tier Cache, LangGraph CRAG, SSE streaming, Langfuse tracing | Pending |
| **Phase 3** | 80-question Golden Benchmark (Single, Table, Cross-Paper, Unanswerable) & 4-stage Ablation Study | Pending |
| **Phase 4** | React UI (Chat + Clickable Citations + Live Trace, Naive vs Advanced Compare, Benchmark & Corpus Explorer) | Pending |
| **Phase 5** | CI/CD (GitHub Actions), Docker build, public deploy (Vercel + HF Spaces), final benchmark publish | Pending |

---

## Corpus & Evaluation Benchmark (Preview)

- **Corpus (`ingestion/papers_manifest.json`)**: 45 verified papers — 21 RAG/Retrieval (*Self-RAG, CRAG, RAPTOR, GraphRAG, HippoRAG 1/2, LightRAG, RAGAS, BGE-M3...*), 13 LLM Agents (*ReAct, Reflexion, Toolformer, MetaGPT, AutoGen, SWE-agent, OSWorld...*), 11 Document AI & Long-Context (*Docling, MinerU, SmolDocling, ColPali, OmniDocBench, RULER, LongBench v2...*).
- **Ablation Study (`eval/results/ablation_results.json`)**: *Metrics will be published here upon completing Phase 3 (Naive Baseline vs +Docling/Contextual vs +Hybrid BM25 vs +Reranker & LangGraph CRAG).*

---

## Local Setup (Isolated `.venv`)

> All Python dependencies stay strictly inside isolated virtual environments (`ingestion/.venv` and `backend/.venv`).

```powershell
# 1. Configure free-tier API keys
Copy-Item .env.example .env

# 2. Setup Ingestion virtual environment (offline PDF parsing & Qdrant indexing)
python -m venv ingestion\.venv
.\ingestion\.venv\Scripts\python.exe -m pip install -r ingestion\requirements.txt

# 3. Download 45 arXiv papers, parse with Docling, and upsert to Qdrant Cloud
.\ingestion\.venv\Scripts\python.exe ingestion\download_papers.py
.\ingestion\.venv\Scripts\python.exe ingestion\parse_docling.py
.\ingestion\.venv\Scripts\python.exe ingestion\ingest_qdrant.py --mode both

# 4. Run unit tests (isolated backend/.venv)
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
.\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

---

## Author

**Tang Nhat Minh** — AI Engineer (NLP & LLM Systems) · [GitHub](https://github.com/MinhHCMUSsv)
