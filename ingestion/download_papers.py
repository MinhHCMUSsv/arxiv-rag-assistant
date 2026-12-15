r"""Resumable arXiv metadata & PDF downloader for the ArXivMind curated corpus.

Usage (inside isolated ingestion/.venv):
    .\ingestion\.venv\Scripts\python.exe ingestion\download_papers.py
    .\ingestion\.venv\Scripts\python.exe ingestion\download_papers.py --limit 5
    .\ingestion\.venv\Scripts\python.exe ingestion\download_papers.py --metadata-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().parent / "papers_manifest.json"
RAW_PDF_DIR = ROOT_DIR / "data" / "raw_pdfs"
METADATA_OUTPUT_PATH = ROOT_DIR / "data" / "corpus_metadata.json"

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_PDF_TEMPLATE = "https://arxiv.org/pdf/{arxiv_id}.pdf"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "ArXivMind-ResearchAssistant/1.0 (https://github.com/MinhHCMUSsv/arxiv-rag-assistant)"


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fetch_arxiv_metadata(arxiv_ids: list[str], batch_size: int = 15, delay_s: float = 3.0) -> dict[str, dict[str, Any]]:
    """Fetch official titles, authors, abstracts, and published dates from arXiv Atom API."""
    results: dict[str, dict[str, Any]] = {}
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
        for start in range(0, len(arxiv_ids), batch_size):
            batch = arxiv_ids[start : start + batch_size]
            params = {"id_list": ",".join(batch), "max_results": len(batch)}
            resp = client.get(ARXIV_API_URL, params=params)
            resp.raise_for_status()

            root = ET.fromstring(resp.text)
            for entry in root.findall("atom:entry", ATOM_NS):
                raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS)
                # Extract canonical ID without version suffix (e.g., 2310.11511v2 -> 2310.11511)
                arxiv_id = raw_id.rsplit("/abs/", maxsplit=1)[-1].split("v", maxsplit=1)[0]
                title = " ".join(entry.findtext("atom:title", default="", namespaces=ATOM_NS).split())
                summary = " ".join(entry.findtext("atom:summary", default="", namespaces=ATOM_NS).split())
                published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)
                authors = [
                    a.findtext("atom:name", default="", namespaces=ATOM_NS).strip()
                    for a in entry.findall("atom:author", ATOM_NS)
                ]
                results[arxiv_id] = {
                    "official_title": title,
                    "authors": authors,
                    "abstract": summary,
                    "published": published,
                    "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
                    "pdf_url": ARXIV_PDF_TEMPLATE.format(arxiv_id=arxiv_id),
                }

            if start + batch_size < len(arxiv_ids):
                time.sleep(delay_s)

    return results


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def is_valid_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    with path.open("rb") as f:
        return f.read(5) == b"%PDF-"


def download_pdf(client: httpx.Client, arxiv_id: str, dest: Path, max_retries: int = 3) -> bool:
    """Download a single arXiv PDF with integrity check and retry."""
    if is_valid_pdf(dest):
        return False  # Already present

    url = ARXIV_PDF_TEMPLATE.format(arxiv_id=arxiv_id)
    tmp_path = dest.with_suffix(".pdf.tmp")

    for attempt in range(1, max_retries + 1):
        try:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        f.write(chunk)

            if not is_valid_pdf(tmp_path):
                raise ValueError(f"Downloaded file for {arxiv_id} is not a valid PDF.")

            tmp_path.replace(dest)
            return True
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == max_retries:
                raise RuntimeError(f"Failed to download {arxiv_id} after {max_retries} attempts: {exc}") from exc
            backoff = 3.0 * attempt
            print(f"  [retry {attempt}/{max_retries}] {arxiv_id}: {exc} (sleeping {backoff:.0f}s)")
            time.sleep(backoff)

    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download curated arXiv papers and metadata.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of papers (for smoke testing).")
    parser.add_argument("--metadata-only", action="store_true", help="Only fetch arXiv API metadata without PDFs.")
    parser.add_argument("--delay", type=float, default=3.0, help="Polite delay between arXiv requests in seconds.")
    args = parser.parse_args()

    manifest = load_manifest()
    papers: list[dict[str, Any]] = manifest["papers"]
    if args.limit is not None:
        papers = papers[: args.limit]

    RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    arxiv_ids = [p["arxiv_id"] for p in papers]
    print(f"[1/2] Fetching official arXiv metadata for {len(arxiv_ids)} papers...")
    api_meta = fetch_arxiv_metadata(arxiv_ids, delay_s=args.delay)

    enriched: list[dict[str, Any]] = []
    for p in papers:
        aid = p["arxiv_id"]
        merged = {**p, **api_meta.get(aid, {})}
        enriched.append(merged)

    with METADATA_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "corpus_version": manifest["corpus_version"],
                "total_papers": len(enriched),
                "papers": enriched,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved enriched metadata to {METADATA_OUTPUT_PATH}")

    if args.metadata_only:
        return 0

    print(f"[2/2] Downloading PDFs to {RAW_PDF_DIR} (delay={args.delay}s)...")
    downloaded = 0
    skipped = 0
    failed: list[str] = []
    headers = {"User-Agent": USER_AGENT}

    with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
        for idx, paper in enumerate(enriched, start=1):
            aid = paper["arxiv_id"]
            dest = RAW_PDF_DIR / f"{aid}.pdf"
            try:
                did_download = download_pdf(client, aid, dest)
                if did_download:
                    downloaded += 1
                    print(f"  [{idx:02d}/{len(enriched)}] Downloaded {aid} ({paper['short_name']})")
                    time.sleep(args.delay)
                else:
                    skipped += 1
                    print(f"  [{idx:02d}/{len(enriched)}] Cached     {aid} ({paper['short_name']})")
                paper["pdf_sha256"] = sha256_file(dest)
            except Exception as exc:
                failed.append(aid)
                print(f"  [{idx:02d}/{len(enriched)}] FAILED     {aid}: {exc}", file=sys.stderr)

    # Persist sha256 hashes into corpus metadata
    with METADATA_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "corpus_version": manifest["corpus_version"],
                "total_papers": len(enriched),
                "papers": enriched,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nDone! Downloaded: {downloaded}, Cached: {skipped}, Failed: {len(failed)}")
    if failed:
        print(f"Failed IDs: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
