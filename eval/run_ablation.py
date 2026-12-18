r"""4-Stage Ablation Study Runner for ArXivMind with Resumable Checkpointing & Langfuse Logging.

Stages evaluated on identical benchmark queries:
  Stage 1 — Naive Baseline          : `arxiv_naive` (pypdf fixed chunks + Jina v3 Dense top-5) + single LLM call
  Stage 2 — + Docling & Contextual  : `arxiv_advanced` (Docling tables + Contextual prefix, Dense ONLY — BM25 off)
  Stage 3 — + Hybrid Search (BM25)  : `arxiv_advanced` (Dense + Qdrant BM25 RRF top-5, no Reranker / no LangGraph)
  Stage 4 — Full Advanced (ArXivMind): Full LangGraph CRAG (Router, Cross-Paper Fan-Out, Hybrid RRF, Jina Reranker v2,
                                       Parent-Table Sibling Expansion, Evidence Grader, Retry & Strict Abstention)

Usage:
    .\backend\.venv\Scripts\python.exe eval\run_ablation.py --sample 20 --log-langfuse
    .\backend\.venv\Scripts\python.exe eval\run_ablation.py --full --log-langfuse
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import get_settings  # noqa: E402
from backend.app.main import AppContainer, build_container  # noqa: E402
from backend.app.rag.naive_pipeline import NAIVE_SYSTEM_PROMPT  # noqa: E402
from backend.app.schemas.chat import ChatRequest  # noqa: E402
from eval.metrics import (  # noqa: E402
    abstention_accuracy,
    citation_precision,
    detect_abstention,
    evidence_hit_at_k,
    fact_coverage,
    judge_answer_llm,
    mrr_at_k,
    percentile,
    recall_at_k,
    safe_mean,
    table_chunk_hit_at_k,
)

DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.jsonl"
RESULTS_DIR = ROOT_DIR / "eval" / "results"
RESULTS_JSON = RESULTS_DIR / "ablation_results.json"
DETAILS_JSONL = RESULTS_DIR / "ablation_details.jsonl"

STAGE_META = {
    1: {
        "stage_id": "stage_1_naive",
        "label": "Stage 1: Naive Baseline (pypdf + Dense)",
        "description": "Fixed 800-char pypdf chunks + Jina v3 Dense top-5 + single LLM call",
    },
    2: {
        "stage_id": "stage_2_docling_contextual",
        "label": "Stage 2: + Docling & Contextual",
        "description": "Docling 2-col/table chunks + Contextual Prefix, Dense vector ONLY (BM25 disabled)",
    },
    3: {
        "stage_id": "stage_3_hybrid_bm25",
        "label": "Stage 3: + Hybrid Search (BM25 RRF)",
        "description": "Stage 2 + Qdrant BM25 Sparse fused via RRF top-5 (no Reranker, no LangGraph)",
    },
    4: {
        "stage_id": "stage_4_full_arxivmind",
        "label": "Stage 4: Full ArXivMind (Rerank + LangGraph CRAG)",
        "description": "Stage 3 + 45-Paper Router, Cross-Paper Fan-Out, Jina Reranker v2, Table Expansion & Grader/Abstention",
    },
}


def load_dataset(sample: int | None = None) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if sample is None or sample >= len(items):
        return items

    # Stratified sampling equally across the 4 categories
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_cat.setdefault(it["category"], []).append(it)

    per_cat = max(1, sample // len(by_cat))
    selected: list[dict[str, Any]] = []
    for cat in ["single_paper_method", "table_numeric", "cross_paper", "unanswerable_trap"]:
        selected.extend(by_cat.get(cat, [])[:per_cat])
    return selected[:sample]


def load_checkpoint() -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if DETAILS_JSONL.exists():
        for line in DETAILS_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            records[(rec["stage_id"], rec["item_id"])] = rec
    return records


def append_checkpoint(rec: dict[str, Any]) -> None:
    DETAILS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with DETAILS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def _single_llm_generate(container: AppContainer, query: str, chunks: list[dict[str, Any]]) -> str:
    blocks = [
        f"[{i}] arXiv:{c.get('arxiv_id')} (Sec. {c.get('section', 'Unknown')}, p.{c.get('page_start', '?')}):\n"
        f"{c.get('raw_text', '')}"
        for i, c in enumerate(chunks, start=1)
    ]
    joined = "\n\n---\n\n".join(blocks)
    prompt = f"Context:\n\n{joined}\n\nQuestion: {query}"
    answer, _ = await container.llm.generate_text(
        system=NAIVE_SYSTEM_PROMPT,
        user=prompt,
        temperature=0.1,
        max_tokens=1400,
    )
    return answer


async def run_single_item(
    container: AppContainer,
    stage_num: int,
    item: dict[str, Any],
    *,
    run_judge: bool = True,
) -> dict[str, Any]:
    q = item["question"]
    t0 = time.perf_counter()
    verdict = ""
    route = "direct"

    if stage_num == 1:
        res = await container.naive_rag.run(q, top_k=5)
        answer = res.answer
        retrieved_chunks = [c.model_dump() for c in res.citations]
        retrieved_ids = [c.arxiv_id for c in res.citations]
        latency_ms = res.total_latency_ms
    elif stage_num == 2:
        q_vec = await container.embeddings.embed_query_dense(q)
        chunks = await container.vector_store.search_advanced_dense_only(q_vec, limit=5)
        answer = await _single_llm_generate(container, q, chunks)
        retrieved_chunks = chunks
        retrieved_ids = [str(c.get("arxiv_id", "")) for c in chunks]
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    elif stage_num == 3:
        dense, sp_idx, sp_val = await container.embeddings.embed_query_hybrid(q)
        chunks = await container.vector_store.search_hybrid(
            dense_vector=dense,
            sparse_indices=sp_idx,
            sparse_values=sp_val,
            limit=5,
        )
        answer = await _single_llm_generate(container, q, chunks)
        retrieved_chunks = chunks
        retrieved_ids = [str(c.get("arxiv_id", "")) for c in chunks]
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    elif stage_num == 4:
        res_adv = await container.advanced_rag.run(ChatRequest(query=q, use_cache=False))
        answer = res_adv.answer
        retrieved_chunks = [c.model_dump() for c in res_adv.citations]
        retrieved_ids = [c.arxiv_id for c in res_adv.citations]
        latency_ms = res_adv.total_latency_ms
        verdict = res_adv.verdict
        route = res_adv.route
    else:
        raise ValueError(f"Unsupported stage: {stage_num}")

    expected_ids = item["expected_arxiv_ids"]
    r5 = recall_at_k(retrieved_ids, expected_ids, k=5)
    mrr5 = mrr_at_k(retrieved_ids, expected_ids, k=5)
    ev_hit5 = evidence_hit_at_k(retrieved_chunks, expected_ids, item["expected_facts"], k=5)
    tbl_hit5 = table_chunk_hit_at_k(
        retrieved_chunks,
        expected_ids,
        requires_table=bool(item["requires_table"]),
        k=5,
    )
    fc = fact_coverage(answer, item["expected_facts"]) if item["answerable"] else None
    cp = citation_precision(answer, retrieved_ids) if item["answerable"] else None
    abstained = detect_abstention(answer, verdict)
    abs_acc = abstention_accuracy(answer, answerable=item["answerable"], verdict=verdict)

    faithfulness = None
    correctness = None
    judge_reason = ""
    if run_judge:
        try:
            j = await judge_answer_llm(
                container.llm,
                question=q,
                answerable=item["answerable"],
                ground_truth=item["ground_truth"],
                answer=answer,
                retrieved_chunks=retrieved_chunks,
            )
            faithfulness = round(j.faithfulness, 4)
            correctness = round(j.answer_correctness, 4)
            judge_reason = j.reasoning
        except Exception as exc:
            judge_reason = f"judge_error: {type(exc).__name__}"

    return {
        "stage_id": STAGE_META[stage_num]["stage_id"],
        "stage_num": stage_num,
        "item_id": item["id"],
        "category": item["category"],
        "language": item["language"],
        "answerable": item["answerable"],
        "requires_table": item["requires_table"],
        "route": route,
        "verdict": verdict,
        "abstained": abstained,
        "retrieved_ids": retrieved_ids[:8],
        "expected_ids": expected_ids,
        "recall_at_5": r5,
        "mrr_at_5": mrr5,
        "evidence_hit_at_5": ev_hit5,
        "table_chunk_hit_at_5": tbl_hit5,
        "fact_coverage": fc,
        "citation_precision": cp,
        "abstention_accuracy": abs_acc,
        "faithfulness": faithfulness,
        "answer_correctness": correctness,
        "judge_reason": judge_reason,
        "latency_ms": latency_ms,
        "answer_preview": answer[:300],
    }


def aggregate_results(
    records: list[dict[str, Any]],
    *,
    stages: list[int],
    corpus_version: str,
    sample_size: int,
    total_dataset_size: int,
    verified_count: int,
) -> dict[str, Any]:
    stage_summaries: list[dict[str, Any]] = []
    category_breakdown: dict[str, dict[str, Any]] = {}

    for snum in stages:
        sid = STAGE_META[snum]["stage_id"]
        s_recs = [r for r in records if r["stage_id"] == sid]
        ans_recs = [r for r in s_recs if r["answerable"]]
        unans_recs = [r for r in s_recs if not r["answerable"]]
        table_recs = [r for r in ans_recs if r["category"] == "table_numeric"]
        cross_recs = [r for r in ans_recs if r["category"] == "cross_paper"]
        latencies = [float(r["latency_ms"]) for r in s_recs]

        stage_summaries.append(
            {
                **STAGE_META[snum],
                "evaluated_items": len(s_recs),
                "paper_recall_at_5": safe_mean([r["recall_at_5"] for r in ans_recs]),
                "recall_at_5": safe_mean([r["recall_at_5"] for r in ans_recs]),
                "mrr_at_5": safe_mean([r["mrr_at_5"] for r in ans_recs]),
                "evidence_hit_at_5": safe_mean([r.get("evidence_hit_at_5") for r in ans_recs]),
                "table_chunk_hit_at_5": safe_mean([r.get("table_chunk_hit_at_5") for r in table_recs]),
                "table_recall_at_5": safe_mean([r["recall_at_5"] for r in table_recs]),
                "cross_paper_recall_at_5": safe_mean([r["recall_at_5"] for r in cross_recs]),
                "fact_coverage": safe_mean([r["fact_coverage"] for r in ans_recs]),
                "citation_precision": safe_mean([r["citation_precision"] for r in ans_recs]),
                "faithfulness": safe_mean([r["faithfulness"] for r in s_recs]),
                "answer_correctness": safe_mean([r["answer_correctness"] for r in s_recs]),
                "abstention_accuracy": safe_mean([r["abstention_accuracy"] for r in unans_recs]),
                "answerable_completion_rate": safe_mean([r["abstention_accuracy"] for r in ans_recs]),
                "p50_latency_ms": percentile(latencies, 50),
                "p95_latency_ms": percentile(latencies, 95),
            }
        )

        cat_map: dict[str, Any] = {}
        for cat in ["single_paper_method", "table_numeric", "cross_paper", "unanswerable_trap"]:
            c_recs = [r for r in s_recs if r["category"] == cat]
            cat_map[cat] = {
                "count": len(c_recs),
                "recall_at_5": safe_mean([r["recall_at_5"] for r in c_recs]),
                "fact_coverage": safe_mean([r["fact_coverage"] for r in c_recs]),
                "answer_correctness": safe_mean([r["answer_correctness"] for r in c_recs]),
                "abstention_accuracy": safe_mean([r["abstention_accuracy"] for r in c_recs]),
            }
        category_breakdown[sid] = cat_map

    dataset_status = (
        f"Human-verified Golden ({verified_count}/{total_dataset_size})"
        if verified_count == total_dataset_size
        else f"Document-grounded Silver Draft ({verified_count}/{total_dataset_size} human-verified; audit via eval/review_sheet.md)"
    )

    return {
        "corpus_version": corpus_version,
        "generated_at": datetime.now(UTC).isoformat(),
        "sample_size": sample_size,
        "total_dataset_size": total_dataset_size,
        "dataset_status": dataset_status,
        "stages": stage_summaries,
        "category_breakdown": category_breakdown,
        "notes": (
            f"Evaluated {sample_size} stratified questions across 4 isolated ablation stages "
            f"(5/category on sample run, 20/category on --full). All retrieval and abstention metrics are 100% deterministic."
        ),
    }


def log_summary_to_langfuse(container: AppContainer, summary: dict[str, Any]) -> None:
    obs = container.observability
    if not obs._enabled or obs._client is None:
        print("[Langfuse] Observability disabled; skipping summary upload.")
        return
    try:
        if hasattr(obs._client, "start_as_current_observation"):
            with obs._client.start_as_current_observation(
                name="arxivmind.ablation_study",
                as_type="evaluator",
                input={
                    "sample_size": summary["sample_size"],
                    "total_dataset_size": summary["total_dataset_size"],
                    "corpus_version": summary["corpus_version"],
                },
                metadata={"dataset_status": summary["dataset_status"]},
            ) as root:
                for st in summary["stages"]:
                    with obs._client.start_as_current_observation(
                        name=st["stage_id"],
                        as_type="span",
                        output=st,
                    ):
                        pass
                root.update(output={"stages": summary["stages"]})
                trace_id = getattr(root, "trace_id", None)
                if trace_id and hasattr(obs._client, "create_score") and summary["stages"]:
                    final_st = summary["stages"][-1]
                    for metric_key in [
                        "recall_at_5",
                        "cross_paper_recall_at_5",
                        "citation_precision",
                        "fact_coverage",
                        "abstention_accuracy",
                        "answer_correctness",
                    ]:
                        val = final_st.get(metric_key)
                        if val is not None:
                            obs._client.create_score(
                                trace_id=trace_id,
                                name=f"stage4_{metric_key}",
                                value=float(val),
                            )
        obs._client.flush()
        print("[Langfuse] Logged 4-stage ablation observation tree & scores to Langfuse Cloud.")
    except Exception as exc:
        print(f"[Langfuse] Logging warning: {exc}", file=sys.stderr)


async def run_eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    container = build_container(settings)
    stages = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    all_items = load_dataset(sample=None)
    verified_count = sum(1 for it in all_items if it.get("verified_by_human"))
    items = load_dataset(sample=None if args.full else args.sample)

    if args.reset and DETAILS_JSONL.exists():
        DETAILS_JSONL.unlink()

    checkpoint = load_checkpoint()
    print(
        f"Running ArXivMind Ablation Study | items={len(items)}/{len(all_items)} | "
        f"stages={stages} | judge={'ON' if not args.skip_judge else 'OFF'} | cached_runs={len(checkpoint)}",
        flush=True,
    )

    try:
        for snum in stages:
            sid = STAGE_META[snum]["stage_id"]
            print(f"\n=== {STAGE_META[snum]['label']} ===", flush=True)
            for idx, item in enumerate(items, start=1):
                key = (sid, item["id"])
                if key in checkpoint:
                    rec = checkpoint[key]
                    print(f"  [{idx:02d}/{len(items)}] {item['id']} (cached) r@5={rec['recall_at_5']} corr={rec['answer_correctness']}", flush=True)
                    continue

                rec = await run_single_item(container, snum, item, run_judge=not args.skip_judge)
                checkpoint[key] = rec
                append_checkpoint(rec)
                print(
                    f"  [{idx:02d}/{len(items)}] {item['id']} ({item['category'][:6]}) "
                    f"r@5={rec['recall_at_5']} fact={rec['fact_coverage']} "
                    f"abs_acc={rec['abstention_accuracy']} corr={rec['answer_correctness']} "
                    f"({rec['latency_ms']:.0f}ms)",
                    flush=True,
                )
                # Polite pacing for free-tier APIs (Groq 8k TPM & Jina RPM)
                await asyncio.sleep(args.sleep)

        selected_ids = {it["id"] for it in items}
        active_records = [r for r in checkpoint.values() if r["item_id"] in selected_ids]
        present_stage_nums = sorted({int(r["stage_num"]) for r in active_records if int(r["stage_num"]) in STAGE_META})
        summary = aggregate_results(
            active_records,
            stages=present_stage_nums or stages,
            corpus_version=settings.corpus_version,
            sample_size=len(items),
            total_dataset_size=len(all_items),
            verified_count=verified_count,
        )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved ablation results to {RESULTS_JSON}", flush=True)

        # Print clean console summary table
        print("\n| Stage | R@5 | Table R@5 | Cross R@5 | FactCov | Faith | Corr | Abstain | p95 (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for st in summary["stages"]:
            print(
                f"| {st['label']} | {st['recall_at_5']} | {st['table_recall_at_5']} | "
                f"{st['cross_paper_recall_at_5']} | {st['fact_coverage']} | {st['faithfulness']} | "
                f"{st['answer_correctness']} | {st['abstention_accuracy']} | {st['p95_latency_ms']} |"
            )

        if args.log_langfuse:
            log_summary_to_langfuse(container, summary)
        return 0
    finally:
        await container.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-Stage Ablation Study for ArXivMind.")
    parser.add_argument("--sample", type=int, default=20, help="Stratified sample size across 4 categories.")
    parser.add_argument("--full", action="store_true", help="Run all 80 benchmark questions.")
    parser.add_argument("--stages", type=str, default="1,2,3,4", help="Comma-separated stage numbers (1,2,3,4).")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-as-a-Judge (deterministic metrics only).")
    parser.add_argument("--log-langfuse", action="store_true", help="Upload summary trace to Langfuse Cloud.")
    parser.add_argument("--sleep", type=float, default=1.2, help="Pacing sleep between items in seconds.")
    parser.add_argument("--reset", action="store_true", help="Clear previous checkpoint before running.")
    args = parser.parse_args()
    return asyncio.run(run_eval(args))


if __name__ == "__main__":
    raise SystemExit(main())
