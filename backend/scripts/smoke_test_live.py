r"""Live End-to-End Smoke Test for ArXivMind Phase 2 (hits real Qdrant, Groq, Gemini, Jina, Langfuse).

Usage:
    .\backend\.venv\Scripts\python.exe backend\scripts\smoke_test_live.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import get_settings  # noqa: E402
from backend.app.main import build_container  # noqa: E402
from backend.app.schemas.chat import ChatRequest  # noqa: E402


async def run_smoke() -> int:
    settings = get_settings()
    container = build_container(settings)
    try:
        connected, cols = await container.vector_store.health_check()
        print(f"[HEALTH] qdrant_connected={connected} | collections={cols}")
        if not connected or cols.get(settings.qdrant_collection_advanced, 0) == 0:
            print("[ERROR] arxiv_advanced collection is empty or unreachable.", file=sys.stderr)
            return 1

        cases = [
            ("1. Single-Paper Table QA", ChatRequest(query="What are Self-RAG 7B and 13B scores on PopQA and TriviaQA?", use_cache=True)),
            ("2. L1 Exact Cache Hit", ChatRequest(query="What are Self-RAG 7B and 13B scores on PopQA and TriviaQA?", use_cache=True)),
            ("3. Vietnamese Cross-Paper Compare", ChatRequest(query="So sánh cơ chế retrieval và kiểm chứng bằng chứng của Self-RAG và Corrective RAG (CRAG)?", use_cache=False)),
            ("4. Out-of-Corpus Abstention Trap", ChatRequest(query="What is DeepSeek-R1's pass@1 score on AIME 2024?", use_cache=False)),
        ]

        for label, req in cases:
            print(f"\n{'=' * 72}\n[{label}]\nQuery: {req.query}")
            res = await container.advanced_rag.run(req)
            print(
                f"Route={res.route} | Verdict={res.verdict} | Cache={res.cache_hit} | "
                f"Latency={res.total_latency_ms}ms | Citations={len(res.citations)} | Model={res.model_used}"
            )
            for step in res.trace:
                print(f"  - {step.node:20s} [{step.status:8s}] {step.duration_ms:7.1f}ms | {step.summary}")
            print(f"\nAnswer preview:\n{res.answer[:600]}")

        # Quick side-by-side Naive vs Advanced check
        print(f"\n{'=' * 72}\n[5. Naive vs Advanced Compare]")
        q = "Compare Docling and MinerU parsing approaches."
        naive, adv = await asyncio.gather(
            container.naive_rag.run(q),
            container.advanced_rag.run(ChatRequest(query=q, use_cache=False)),
        )
        print(f"Naive   : {naive.total_latency_ms}ms | citations={len(naive.citations)} | preview={naive.answer[:200]!r}")
        print(f"Advanced: {adv.total_latency_ms}ms | route={adv.route} | verdict={adv.verdict} | citations={len(adv.citations)}")
        return 0
    finally:
        await container.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_smoke()))
