r"""Layout-aware PDF parser (Docling) + Naive baseline parser (pypdf) with per-paper caching.

Usage (inside isolated ingestion/.venv):
    .\ingestion\.venv\Scripts\python.exe ingestion\parse_docling.py
    .\ingestion\.venv\Scripts\python.exe ingestion\parse_docling.py --mode both --limit 5
    .\ingestion\.venv\Scripts\python.exe ingestion\parse_docling.py --mode pypdf
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().parent / "papers_manifest.json"
RAW_PDF_DIR = ROOT_DIR / "data" / "raw_pdfs"
PARSED_DOCLING_DIR = ROOT_DIR / "data" / "parsed" / "docling"
PARSED_PYPDF_DIR = ROOT_DIR / "data" / "parsed" / "pypdf"


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)["papers"]


def parse_with_pypdf(pdf_path: Path, paper: dict[str, Any]) -> dict[str, Any]:
    """Extract raw page-by-page text using pypdf (Naive RAG baseline)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: list[dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_num, "text": text})

    return {
        "arxiv_id": paper["arxiv_id"],
        "short_name": paper["short_name"],
        "title": paper["title"],
        "year": paper["year"],
        "category": paper["category"],
        "parser": "pypdf",
        "num_pages": len(reader.pages),
        "pages": pages,
    }


def _extract_page_no(item: Any) -> int:
    prov = getattr(item, "prov", None)
    if prov and len(prov) > 0:
        page_no = getattr(prov[0], "page_no", None)
        if isinstance(page_no, int):
            return page_no
    return 1


def parse_with_docling(converter: Any, pdf_path: Path, paper: dict[str, Any]) -> dict[str, Any]:
    """Parse 2-column scientific PDF with Docling preserving reading order, sections, and Markdown tables."""
    from docling_core.types.doc import DocItemLabel, SectionHeaderItem, TableItem

    conv_result = converter.convert(str(pdf_path))
    doc = conv_result.document

    elements: list[dict[str, Any]] = []
    current_section = "Abstract / Preamble"
    table_counter = 0

    for item, _level in doc.iterate_items():
        page_no = _extract_page_no(item)
        label = getattr(item, "label", None)

        if isinstance(item, SectionHeaderItem) or label == DocItemLabel.SECTION_HEADER:
            heading_text = (getattr(item, "text", "") or "").strip()
            if heading_text:
                current_section = heading_text
                elements.append(
                    {
                        "type": "heading",
                        "section": current_section,
                        "page": page_no,
                        "content": heading_text,
                    }
                )
            continue

        if isinstance(item, TableItem) or label == DocItemLabel.TABLE:
            table_counter += 1
            try:
                md_table = item.export_to_markdown(doc=doc).strip()
            except TypeError:
                md_table = item.export_to_markdown().strip()

            caption = ""
            if hasattr(item, "caption_text"):
                try:
                    caption = (item.caption_text(doc) or "").strip()
                except Exception:
                    caption = ""

            if md_table:
                elements.append(
                    {
                        "type": "table",
                        "section": current_section,
                        "page": page_no,
                        "table_index": table_counter,
                        "caption": caption,
                        "content": md_table,
                    }
                )
            continue

        # Narrative text, list items, formulas, captions
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue

        elem_type = "formula" if label == DocItemLabel.FORMULA else "text"
        elements.append(
            {
                "type": elem_type,
                "section": current_section,
                "page": page_no,
                "content": text,
            }
        )

    return {
        "arxiv_id": paper["arxiv_id"],
        "short_name": paper["short_name"],
        "title": paper["title"],
        "year": paper["year"],
        "category": paper["category"],
        "parser": "docling",
        "num_elements": len(elements),
        "num_tables": table_counter,
        "elements": elements,
    }


def build_docling_converter() -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False  # arXiv PDFs contain native digital text; disables slow OCR
    pipeline_options.do_table_structure = True

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse arXiv PDFs with Docling and/or pypdf.")
    parser.add_argument(
        "--mode",
        choices=["docling", "pypdf", "both"],
        default="both",
        help="Which parser pipeline to run.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of papers.")
    parser.add_argument("--force", action="store_true", help="Re-parse even if cached JSON exists.")
    args = parser.parse_args()

    papers = load_manifest()
    if args.limit is not None:
        papers = papers[: args.limit]

    PARSED_DOCLING_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_PYPDF_DIR.mkdir(parents=True, exist_ok=True)

    converter = build_docling_converter() if args.mode in ("docling", "both") else None
    failures: list[str] = []

    for idx, paper in enumerate(papers, start=1):
        aid = paper["arxiv_id"]
        pdf_path = RAW_PDF_DIR / f"{aid}.pdf"
        if not pdf_path.exists():
            print(f"[{idx:02d}/{len(papers)}] MISSING PDF {aid} — run download_papers.py first.", file=sys.stderr)
            failures.append(aid)
            continue

        if args.mode in ("pypdf", "both"):
            out_pypdf = PARSED_PYPDF_DIR / f"{aid}.json"
            if args.force or not out_pypdf.exists():
                t0 = time.perf_counter()
                parsed = parse_with_pypdf(pdf_path, paper)
                out_pypdf.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"[{idx:02d}/{len(papers)}] pypdf   {aid}: {parsed['num_pages']} pages ({time.perf_counter()-t0:.1f}s)")
            else:
                print(f"[{idx:02d}/{len(papers)}] pypdf   {aid}: cached")

        if args.mode in ("docling", "both"):
            out_docling = PARSED_DOCLING_DIR / f"{aid}.json"
            if args.force or not out_docling.exists():
                t0 = time.perf_counter()
                try:
                    parsed = parse_with_docling(converter, pdf_path, paper)
                    out_docling.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(
                        f"[{idx:02d}/{len(papers)}] docling {aid}: "
                        f"{parsed['num_elements']} elems, {parsed['num_tables']} tables ({time.perf_counter()-t0:.1f}s)"
                    )
                except Exception as exc:
                    failures.append(aid)
                    print(f"[{idx:02d}/{len(papers)}] docling FAILED {aid}: {exc}", file=sys.stderr)
            else:
                print(f"[{idx:02d}/{len(papers)}] docling {aid}: cached")

    if failures:
        print(f"\nCompleted with {len(failures)} failures: {failures}", file=sys.stderr)
        return 1
    print("\nAll requested papers parsed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
