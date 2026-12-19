"""Unit tests for Phase 3 benchmark dataset integrity and deterministic evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

from eval.metrics import (
    abstention_accuracy,
    citation_precision,
    detect_abstention,
    evidence_hit_at_k,
    fact_coverage,
    mrr_at_k,
    percentile,
    recall_at_k,
    table_chunk_hit_at_k,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = ROOT_DIR / "ingestion" / "papers_manifest.json"
DATASET_PATH = ROOT_DIR / "eval" / "golden_dataset.jsonl"
REVIEW_SHEET_PATH = ROOT_DIR / "eval" / "review_sheet.md"


def test_golden_dataset_structure_and_grounding() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    valid_ids = {p["arxiv_id"] for p in manifest["papers"]}

    items = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(items) == 80
    assert REVIEW_SHEET_PATH.exists()

    seen_ids: set[str] = set()
    cat_counts: dict[str, int] = {}
    vi_count = 0

    for it in items:
        assert it["id"] not in seen_ids
        seen_ids.add(it["id"])
        cat_counts[it["category"]] = cat_counts.get(it["category"], 0) + 1
        if it["language"] == "vi":
            vi_count += 1
        if it["answerable"]:
            assert len(it["expected_arxiv_ids"]) >= 1
            for aid in it["expected_arxiv_ids"]:
                assert aid in valid_ids, f"Unknown arXiv ID {aid} in {it['id']}"
            assert len(it["expected_facts"]) >= 2
        else:
            assert it["expected_arxiv_ids"] == []
            assert it["category"] == "unanswerable_trap"

    assert cat_counts == {
        "single_paper_method": 20,
        "table_numeric": 20,
        "cross_paper": 20,
        "unanswerable_trap": 20,
    }
    assert vi_count >= 12, "Expected bilingual Vietnamese cross-lingual benchmark coverage"


def test_deterministic_retrieval_and_safety_metrics() -> None:
    assert recall_at_k(["2310.11511", "2401.15884", "2408.09869"], ["2310.11511", "2401.15884"], k=5) == 1.0
    assert recall_at_k(["2310.11511", "2408.09869"], ["2310.11511", "2401.15884"], k=5) == 0.5
    assert recall_at_k(["2310.11511"], [], k=5) is None

    assert mrr_at_k(["2408.09869", "2310.11511"], ["2310.11511"], k=5) == 0.5
    assert mrr_at_k(["2408.09869"], ["2310.11511"], k=5) == 0.0

    assert fact_coverage("Self-RAG 13B scores 55.8 on PopQA and 69.3 on TriviaQA.", ["55.8", "69.3"]) == 1.0
    assert fact_coverage("Only 55.8 is mentioned.", ["55.8", "69.3"]) == 0.5

    assert citation_precision("See [arXiv:2310.11511, p.8] and [arXiv:9999.99999].", ["2310.11511"]) == 0.5
    assert citation_precision("See [arXiv:2310.11511, p.8].", ["2310.11511"]) == 1.0

    assert detect_abstention("**Insufficient Evidence in Corpus (Abstention)**", "insufficient") is True
    assert detect_abstention("DeepSeek-R1 is not included in the provided corpus.") is True
    assert abstention_accuracy("DeepSeek-R1 is not present in the provided corpus.", answerable=False) == 1.0
    assert abstention_accuracy("DeepSeek-R1 scores 79.8% on AIME 2024.", answerable=False) == 0.0
    assert abstention_accuracy("Self-RAG uses reflection tokens.", answerable=True, verdict="sufficient") == 1.0

    assert percentile([100.0, 200.0, 300.0, 400.0, 500.0], 95) == 500.0

    chunks = [
        {"arxiv_id": "2310.11511", "chunk_type": "text", "raw_text": "Intro about Self-RAG."},
        {"arxiv_id": "2310.11511", "chunk_type": "table", "raw_text": "| SELF-RAG 13B | 55.8 | 69.3 |"},
    ]
    assert evidence_hit_at_k(chunks, ["2310.11511"], ["55.8", "69.3", "74.5"], k=5) == 2 / 3
    assert evidence_hit_at_k(chunks, ["2408.09869"], ["1.34"], k=5) == 0.0
    assert table_chunk_hit_at_k(chunks, ["2310.11511"], requires_table=True, k=5) == 1.0
    assert table_chunk_hit_at_k(chunks[:1], ["2310.11511"], requires_table=True, k=5) == 0.0
    assert table_chunk_hit_at_k(chunks, ["2310.11511"], requires_table=False, k=5) is None


def test_boundary_aware_fact_matching_and_gt_self_consistency() -> None:
    # Prevent false positives from short numeric / alphabetic tokens
    assert fact_coverage("Hallucination rate is 50% and 10%.", ["0%"]) == 0.0
    assert fact_coverage("Hallucination rate is 0% vs 56%.", ["0%", "56%"]) == 1.0
    assert fact_coverage("Max dim is 1024.", ["24"]) == 0.0
    assert fact_coverage("Max dim is 1024 with 24 layers.", ["1024", "24"]) == 1.0
    assert fact_coverage("Score is 18.5%.", ["18.0"]) == 0.0
    assert fact_coverage("Score is 18% (18.00%).", ["18.0"]) == 1.0
    assert fact_coverage("Bộ dữ liệu gồm 4.409 câu hỏi.", ["4,409"]) == 1.0
    assert fact_coverage("Results depend on context extension.", ["end"]) == 0.0
    assert fact_coverage("Information at the beginning or end.", ["beginning", "end"]) == 1.0

    # Every answerable benchmark item's own ground_truth must score 1.0 on its expected_facts
    items = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    for it in items:
        if it["answerable"]:
            score = fact_coverage(it["ground_truth"], it["expected_facts"])
            assert score == 1.0, f"{it['id']} ground_truth failed its own expected_facts (score={score})"
