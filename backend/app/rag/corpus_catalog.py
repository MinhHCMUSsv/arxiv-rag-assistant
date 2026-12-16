"""Loads the 45-paper manifest (+ optional enriched arXiv metadata) for routing and API endpoints."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from backend.app.config import ROOT_DIR
from backend.app.schemas.document import PaperInfo

MANIFEST_PATH = ROOT_DIR / "ingestion" / "papers_manifest.json"
ENRICHED_META_PATH = ROOT_DIR / "data" / "corpus_metadata.json"


@lru_cache(maxsize=1)
def load_corpus_catalog() -> tuple[str, list[PaperInfo]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    corpus_version: str = manifest.get("corpus_version", "v1.0-45papers")

    enriched_by_id: dict[str, dict[str, Any]] = {}
    if ENRICHED_META_PATH.exists():
        meta = json.loads(ENRICHED_META_PATH.read_text(encoding="utf-8"))
        for item in meta.get("papers", []):
            enriched_by_id[item["arxiv_id"]] = item

    papers: list[PaperInfo] = []
    for p in manifest["papers"]:
        aid = p["arxiv_id"]
        extra = enriched_by_id.get(aid, {})
        papers.append(
            PaperInfo(
                arxiv_id=aid,
                short_name=p["short_name"],
                title=extra.get("official_title") or p["title"],
                year=int(p["year"]),
                category=p["category"],
                focus=p["focus"],
                authors=extra.get("authors", []),
                abstract=extra.get("abstract", ""),
                abs_url=extra.get("abs_url") or f"https://arxiv.org/abs/{aid}",
                pdf_url=extra.get("pdf_url") or f"https://arxiv.org/pdf/{aid}.pdf",
            )
        )
    return corpus_version, papers


@lru_cache(maxsize=1)
def get_valid_arxiv_ids() -> frozenset[str]:
    _, papers = load_corpus_catalog()
    return frozenset(p.arxiv_id for p in papers)


@lru_cache(maxsize=1)
def build_compact_catalog_prompt() -> str:
    """Compact 45-line index injected into the Router prompt (~750 tokens total)."""
    _, papers = load_corpus_catalog()
    lines = [f"- {p.arxiv_id} | {p.short_name} ({p.year}) [{p.category}]" for p in papers]
    return "\n".join(lines)
