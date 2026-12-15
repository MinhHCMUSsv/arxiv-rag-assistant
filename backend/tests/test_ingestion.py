"""Unit tests for Phase 1 corpus manifest integrity and Naive vs Advanced chunking pipelines."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ingestion.chunking import (
    chunk_advanced_docling,
    chunk_naive_pypdf,
    normalize_section_bucket,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

MANIFEST_PATH = ROOT_DIR / "ingestion" / "papers_manifest.json"
ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")


def test_manifest_has_45_unique_valid_papers() -> None:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    papers = data["papers"]

    assert len(papers) == 45, f"Expected 45 papers, got {len(papers)}"

    ids = [p["arxiv_id"] for p in papers]
    assert len(set(ids)) == 45, "Duplicate arXiv IDs found in manifest"

    categories: dict[str, int] = {}
    for paper in papers:
        assert ARXIV_ID_RE.match(paper["arxiv_id"]), f"Invalid arXiv ID format: {paper['arxiv_id']}"
        assert paper["short_name"].strip()
        assert paper["title"].strip()
        assert 2022 <= int(paper["year"]) <= 2026
        cat = paper["category"]
        categories[cat] = categories.get(cat, 0) + 1

    assert categories == {"rag_retrieval": 21, "llm_agents": 13, "document_ai": 11}


def test_section_bucket_normalization() -> None:
    assert normalize_section_bucket("1 Introduction") == "introduction"
    assert normalize_section_bucket("3.2 Methodology and Architecture") == "method"
    assert normalize_section_bucket("4.1 Main Experiments & Ablation") == "experiments"
    assert normalize_section_bucket("6 Limitations and Ethical Considerations") == "limitations"
    assert normalize_section_bucket("References") == "references"
    assert normalize_section_bucket("Appendix A: Hyperparameters") == "appendix"
    assert normalize_section_bucket("Random Custom Heading") == "other"


def test_naive_pypdf_chunking_and_determinism() -> None:
    sample_doc = {
        "arxiv_id": "2310.11511",
        "short_name": "Self-RAG",
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
        "year": 2023,
        "category": "rag_retrieval",
        "pages": [
            {"page": 1, "text": "A " * 500},
            {"page": 2, "text": "B " * 500},
        ],
    }

    chunks_first = chunk_naive_pypdf(sample_doc, chunk_size=800, chunk_overlap=100)
    chunks_second = chunk_naive_pypdf(sample_doc, chunk_size=800, chunk_overlap=100)

    assert len(chunks_first) >= 3
    assert [c.point_id for c in chunks_first] == [c.point_id for c in chunks_second]
    assert all(c.chunk_type == "text" for c in chunks_first)
    assert chunks_first[0].page_start == 1
    assert chunks_first[-1].page_end == 2


def test_advanced_docling_preserves_tables_and_contextual_prefix() -> None:
    sample_table = "\n".join(
        [
            "| Model | PopQA | TriviaQA | PubHealth |",
            "| --- | --- | --- | --- |",
            "| Llama2-7B | 14.7 | 30.5 | 34.2 |",
            "| Self-RAG 7B | 54.9 | 66.4 | 72.4 |",
            "| Self-RAG 13B | 55.8 | 69.3 | 74.5 |",
        ]
    )

    sample_doc = {
        "arxiv_id": "2310.11511",
        "short_name": "Self-RAG",
        "title": "Self-RAG: Learning to Retrieve, Generate, and Critique",
        "year": 2023,
        "category": "rag_retrieval",
        "elements": [
            {"type": "heading", "section": "3 Method", "page": 3, "content": "3 Method"},
            {"type": "text", "section": "3 Method", "page": 3, "content": "Self-RAG introduces reflection tokens to adaptively retrieve passages."},
            {"type": "heading", "section": "4 Experiments", "page": 6, "content": "4 Experiments"},
            {"type": "text", "section": "4 Experiments", "page": 6, "content": "We evaluate Self-RAG across open-domain QA and fact verification benchmarks."},
            {
                "type": "table",
                "section": "4 Experiments",
                "page": 7,
                "caption": "Table 1: Main benchmark results across QA datasets.",
                "content": sample_table,
            },
            {"type": "heading", "section": "References", "page": 12, "content": "References"},
            {"type": "text", "section": "References", "page": 12, "content": "[1] Lewis et al., 2020. Retrieval-Augmented Generation."},
        ],
    }

    chunks = chunk_advanced_docling(sample_doc, target_chars=1200, overlap_chars=180)

    # References section must be excluded by default
    assert all(c.section_bucket != "references" for c in chunks)

    # Separate chunks for Method, Experiments narrative, and intact Table
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    table_chunk = table_chunks[0]
    assert "| Self-RAG 13B | 55.8 | 69.3 | 74.5 |" in table_chunk.raw_text
    assert "[Paper: Self-RAG (2023) | arXiv:2310.11511 | Section: 4 Experiments | Type: table | p.7]" in table_chunk.contextual_text
    assert "Caption: Table 1: Main benchmark results across QA datasets." in table_chunk.contextual_text
    assert table_chunk.section_bucket == "experiments"

    # Narrative chunks must never mix sections
    method_chunks = [c for c in chunks if c.section_bucket == "method"]
    assert len(method_chunks) == 1
    assert "reflection tokens" in method_chunks[0].raw_text
    assert "open-domain QA" not in method_chunks[0].raw_text


def test_oversized_table_repeats_markdown_header() -> None:
    rows = [f"| Row-{i} | {i * 1.5:.1f} | {i * 2.0:.1f} |" for i in range(60)]
    big_table = "| Metric | Score A | Score B |\n| --- | --- | --- |\n" + "\n".join(rows)

    sample_doc = {
        "arxiv_id": "2412.07626",
        "short_name": "OmniDocBench",
        "title": "OmniDocBench",
        "year": 2024,
        "category": "document_ai",
        "elements": [
            {"type": "heading", "section": "4 Results", "page": 5, "content": "4 Results"},
            {"type": "table", "section": "4 Results", "page": 5, "caption": "Table 2", "content": big_table},
        ],
    }

    chunks = chunk_advanced_docling(sample_doc, max_table_chars=600)
    assert len(chunks) >= 3
    for c in chunks:
        assert c.chunk_type == "table"
        assert c.raw_text.startswith("| Metric | Score A | Score B |\n| --- | --- | --- |")


def test_deterministic_ids_change_when_content_changes() -> None:
    base_doc = {
        "arxiv_id": "2401.15884",
        "short_name": "CRAG",
        "title": "Corrective Retrieval Augmented Generation",
        "year": 2024,
        "category": "rag_retrieval",
        "elements": [
            {"type": "heading", "section": "3 Method", "page": 2, "content": "3 Method"},
            {"type": "text", "section": "3 Method", "page": 2, "content": "Version one text."},
        ],
    }
    modified_doc = {
        **base_doc,
        "elements": [
            {"type": "heading", "section": "3 Method", "page": 2, "content": "3 Method"},
            {"type": "text", "section": "3 Method", "page": 2, "content": "Version two text."},
        ],
    }

    c1 = chunk_advanced_docling(base_doc)
    c1_repeat = chunk_advanced_docling(base_doc)
    c2 = chunk_advanced_docling(modified_doc)

    assert c1[0].point_id == c1_repeat[0].point_id
    assert c1[0].point_id != c2[0].point_id
