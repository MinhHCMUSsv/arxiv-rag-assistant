"""Chunking pipelines for ArXivMind: Naive Baseline vs Layout-Aware Contextual Chunker.

Kept free of heavy PDF/ML imports so unit tests can run inside lightweight backend/.venv.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import asdict, dataclass
from typing import Any

SECTION_BUCKET_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"\b(abstract|preamble)\b", re.IGNORECASE)),
    ("introduction", re.compile(r"\b(intro|introduction|overview|background)\b", re.IGNORECASE)),
    ("related_work", re.compile(r"\b(related\s+works?|prior\s+works?|literature)\b", re.IGNORECASE)),
    ("method", re.compile(r"\b(methods?|methodology|approach(?:es)?|frameworks?|architectures?|models?|algorithms?|designs?|systems?)\b", re.IGNORECASE)),
    ("experiments", re.compile(r"\b(experiments?|experimental|evaluations?|results?|benchmarks?|ablations?|analysis|performance|setup)\b", re.IGNORECASE)),
    ("limitations", re.compile(r"\b(limitations?|ethics?|ethical|broader\s+impact|risks?|failures?|discussions?)\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"\b(conclusions?|future\s+work|summary)\b", re.IGNORECASE)),
    ("references", re.compile(r"\b(references?|bibliography)\b", re.IGNORECASE)),
    ("appendix", re.compile(r"\b(appendix|appendices|supplementary)\b", re.IGNORECASE)),
]


@dataclass(frozen=True)
class DocumentChunk:
    point_id: str
    content_hash: str
    arxiv_id: str
    short_name: str
    title: str
    year: int
    category: str
    section: str
    section_bucket: str
    chunk_type: str  # "text" | "table"
    page_start: int
    page_end: int
    chunk_index: int
    raw_text: str
    contextual_text: str
    table_caption: str = ""

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


def normalize_section_bucket(section: str) -> str:
    """Map arbitrary paper headings (e.g. '4.2 Ablation Studies') to canonical filter buckets."""
    cleaned = section.strip()
    for bucket, pattern in SECTION_BUCKET_RULES:
        if pattern.search(cleaned):
            return bucket
    return "other"


def make_content_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def make_deterministic_point_id(mode: str, arxiv_id: str, chunk_index: int, content_hash: str) -> str:
    """Deterministic UUIDv5 enabling idempotent incremental upsert into Qdrant."""
    seed = f"arxivmind:{mode}:{arxiv_id}:{chunk_index}:{content_hash}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, seed))


def build_contextual_prefix(
    *,
    short_name: str,
    year: int,
    arxiv_id: str,
    section: str,
    chunk_type: str,
    page_start: int,
    page_end: int,
    table_caption: str = "",
) -> str:
    page_label = f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"
    header = (
        f"[Paper: {short_name} ({year}) | arXiv:{arxiv_id} | "
        f"Section: {section} | Type: {chunk_type} | {page_label}]"
    )
    if table_caption:
        header += f"\nCaption: {table_caption}"
    return header


def chunk_naive_pypdf(
    parsed_doc: dict[str, Any],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Stage 1 Naive RAG Baseline: flat character splitting across concatenated pypdf pages."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    pages = parsed_doc.get("pages", [])
    if not pages:
        return []

    full_parts: list[str] = []
    page_offsets: list[tuple[int, int, int]] = []  # (start_char, end_char, page_no)
    cursor = 0
    for page_obj in pages:
        page_text = (page_obj.get("text") or "").strip()
        if not page_text:
            continue
        start = cursor
        full_parts.append(page_text)
        cursor += len(page_text) + 2  # "\n\n" separator
        page_offsets.append((start, cursor, int(page_obj.get("page", 1))))

    full_text = "\n\n".join(full_parts)
    if not full_text:
        return []

    def _page_for_pos(pos: int) -> int:
        for start, end, pno in page_offsets:
            if start <= pos < end:
                return pno
        return page_offsets[-1][2]

    chunks: list[DocumentChunk] = []
    step = chunk_size - chunk_overlap
    idx = 0
    pos = 0
    while pos < len(full_text):
        piece = full_text[pos : pos + chunk_size].strip()
        if piece:
            p_start = _page_for_pos(pos)
            p_end = _page_for_pos(min(pos + len(piece) - 1, len(full_text) - 1))
            c_hash = make_content_hash(piece)
            pid = make_deterministic_point_id("naive", parsed_doc["arxiv_id"], idx, c_hash)
            chunks.append(
                DocumentChunk(
                    point_id=pid,
                    content_hash=c_hash,
                    arxiv_id=parsed_doc["arxiv_id"],
                    short_name=parsed_doc["short_name"],
                    title=parsed_doc["title"],
                    year=int(parsed_doc["year"]),
                    category=parsed_doc["category"],
                    section="Unknown",
                    section_bucket="other",
                    chunk_type="text",
                    page_start=p_start,
                    page_end=p_end,
                    chunk_index=idx,
                    raw_text=piece,
                    contextual_text=piece,
                )
            )
            idx += 1
        pos += step

    return chunks


def _split_oversized_markdown_table(table_md: str, max_table_chars: int) -> list[str]:
    """Keep tables intact unless truly huge; if split, repeat the Markdown header + separator."""
    if len(table_md) <= max_table_chars:
        return [table_md]

    lines = [ln for ln in table_md.splitlines() if ln.strip()]
    if len(lines) <= 3:
        return [table_md]

    header_lines = lines[:2] if ("---" in lines[1] or ":--" in lines[1] or "--:" in lines[1]) else lines[:1]
    body_lines = lines[len(header_lines) :]
    header_block = "\n".join(header_lines)

    parts: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in body_lines:
        row_len = len(row) + 1
        if current_rows and current_len + row_len > max_table_chars:
            parts.append(header_block + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_block) + row_len
        else:
            current_rows.append(row)
            current_len += row_len

    if current_rows:
        parts.append(header_block + "\n" + "\n".join(current_rows))

    return parts


def _split_long_paragraph(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    """Split an unusually long single paragraph on sentence boundaries."""
    if len(text) <= target_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    segments: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for sent in sentences:
        if not sent:
            continue
        if buf and buf_len + len(sent) + 1 > target_chars:
            segments.append(" ".join(buf))
            # Retain trailing sentences up to overlap_chars
            overlap_buf: list[str] = []
            overlap_len = 0
            for prev in reversed(buf):
                if overlap_len + len(prev) + 1 <= overlap_chars:
                    overlap_buf.insert(0, prev)
                    overlap_len += len(prev) + 1
                else:
                    break
            buf = overlap_buf + [sent]
            buf_len = sum(len(x) + 1 for x in buf)
        else:
            buf.append(sent)
            buf_len += len(sent) + 1

    if buf:
        segments.append(" ".join(buf))

    return segments


def chunk_advanced_docling(
    parsed_doc: dict[str, Any],
    *,
    target_chars: int = 1200,
    overlap_chars: int = 180,
    max_table_chars: int = 4500,
    skip_references: bool = True,
) -> list[DocumentChunk]:
    """Layout-aware, section-respecting, table-intact contextual chunker for Docling JSON."""
    elements = parsed_doc.get("elements", [])
    if not elements:
        return []

    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    # Accumulator for narrative text within the same section
    text_buf: list[tuple[str, int]] = []  # (paragraph_text, page_no)
    text_section = "Abstract / Preamble"
    text_len = 0

    def _emit_chunk(
        raw_text: str,
        *,
        section: str,
        chunk_type: str,
        page_start: int,
        page_end: int,
        table_caption: str = "",
    ) -> None:
        nonlocal chunk_idx
        clean_raw = raw_text.strip()
        if not clean_raw:
            return
        bucket = normalize_section_bucket(section)
        prefix = build_contextual_prefix(
            short_name=parsed_doc["short_name"],
            year=int(parsed_doc["year"]),
            arxiv_id=parsed_doc["arxiv_id"],
            section=section,
            chunk_type=chunk_type,
            page_start=page_start,
            page_end=page_end,
            table_caption=table_caption,
        )
        contextual = f"{prefix}\n{clean_raw}"
        c_hash = make_content_hash(contextual)
        pid = make_deterministic_point_id("advanced", parsed_doc["arxiv_id"], chunk_idx, c_hash)
        chunks.append(
            DocumentChunk(
                point_id=pid,
                content_hash=c_hash,
                arxiv_id=parsed_doc["arxiv_id"],
                short_name=parsed_doc["short_name"],
                title=parsed_doc["title"],
                year=int(parsed_doc["year"]),
                category=parsed_doc["category"],
                section=section,
                section_bucket=bucket,
                chunk_type=chunk_type,
                page_start=page_start,
                page_end=page_end,
                chunk_index=chunk_idx,
                raw_text=clean_raw,
                contextual_text=contextual,
                table_caption=table_caption,
            )
        )
        chunk_idx += 1

    def _flush_text_buffer(*, keep_overlap: bool = False) -> None:
        nonlocal text_buf, text_len
        if not text_buf:
            return
        combined = "\n\n".join(p for p, _ in text_buf)
        pages = [pg for _, pg in text_buf]
        _emit_chunk(
            combined,
            section=text_section,
            chunk_type="text",
            page_start=min(pages),
            page_end=max(pages),
        )
        if keep_overlap and overlap_chars > 0:
            kept: list[tuple[str, int]] = []
            kept_len = 0
            for para, pg in reversed(text_buf):
                if kept_len + len(para) <= overlap_chars or not kept:
                    if len(para) <= overlap_chars * 1.5:
                        kept.insert(0, (para, pg))
                        kept_len += len(para) + 2
                    else:
                        tail = para[-overlap_chars:].lstrip()
                        kept.insert(0, (tail, pg))
                        kept_len += len(tail) + 2
                        break
                else:
                    break
            text_buf = kept
            text_len = kept_len
        else:
            text_buf = []
            text_len = 0

    for elem in elements:
        elem_type = elem.get("type", "text")
        section = (elem.get("section") or "Abstract / Preamble").strip()
        bucket = normalize_section_bucket(section)
        page = int(elem.get("page", 1))
        content = (elem.get("content") or "").strip()

        if skip_references and bucket == "references":
            _flush_text_buffer(keep_overlap=False)
            continue

        if elem_type == "heading":
            _flush_text_buffer(keep_overlap=False)
            text_section = section
            continue

        if elem_type == "table":
            # Never merge table into surrounding text; flush narrative first
            _flush_text_buffer(keep_overlap=False)
            caption = (elem.get("caption") or "").strip()
            for table_part in _split_oversized_markdown_table(content, max_table_chars):
                _emit_chunk(
                    table_part,
                    section=section,
                    chunk_type="table",
                    page_start=page,
                    page_end=page,
                    table_caption=caption,
                )
            continue

        if not content:
            continue

        # Flush if section changed unexpectedly without a heading element
        if section != text_section:
            _flush_text_buffer(keep_overlap=False)
            text_section = section

        for seg in _split_long_paragraph(content, target_chars=target_chars, overlap_chars=overlap_chars):
            if text_buf and text_len + len(seg) + 2 > target_chars:
                _flush_text_buffer(keep_overlap=True)
            text_buf.append((seg, page))
            text_len += len(seg) + 2

    _flush_text_buffer(keep_overlap=False)
    return chunks
