"""Corpus document and benchmark response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PaperInfo(BaseModel):
    arxiv_id: str
    short_name: str
    title: str
    year: int
    category: str
    focus: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    abs_url: str = ""
    pdf_url: str = ""


class CorpusResponse(BaseModel):
    corpus_version: str
    total_papers: int
    categories: dict[str, int]
    papers: list[PaperInfo]


class HealthResponse(BaseModel):
    status: str
    corpus_version: str
    qdrant_connected: bool
    collections: dict[str, int] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)


class BenchmarkResponse(BaseModel):
    status: str
    corpus_version: str
    stages: list[dict[str, Any]] = Field(default_factory=list)
    category_breakdown: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""
