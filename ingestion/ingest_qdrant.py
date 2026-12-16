r"""Incremental Qdrant Cloud ingestion for ArXivMind (Naive Baseline + Advanced Hybrid + Cache init).

Creates and indexes 3 Qdrant collections:
  1. `arxiv_naive`     : Dense vector only (pypdf + fixed 800-char chunks)
  2. `arxiv_advanced`  : Named `dense` (Gemini Embedding) + `bm25` (Qdrant Sparse IDF)
  3. `semantic_cache`  : Dense vector for L2 Semantic Cache (cosine >= 0.96)

Usage (inside isolated ingestion/.venv):
    .\ingestion\.venv\Scripts\python.exe ingestion\ingest_qdrant.py --dry-run
    .\ingestion\.venv\Scripts\python.exe ingestion\ingest_qdrant.py --mode both --limit 5
    .\ingestion\.venv\Scripts\python.exe ingestion\ingest_qdrant.py --mode both
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Ensure repo root is on sys.path for clean sibling imports
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingestion.chunking import DocumentChunk, chunk_advanced_docling, chunk_naive_pypdf  # noqa: E402

PARSED_DOCLING_DIR = ROOT_DIR / "data" / "parsed" / "docling"
PARSED_PYPDF_DIR = ROOT_DIR / "data" / "parsed" / "pypdf"
MANIFEST_PATH = Path(__file__).resolve().parent / "papers_manifest.json"


def load_manifest_ids(limit: int | None = None) -> list[str]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        ids = [p["arxiv_id"] for p in json.load(f)["papers"]]
    return ids[:limit] if limit is not None else ids


def ensure_collections(
    client: Any,
    *,
    naive_col: str,
    advanced_col: str,
    cache_col: str,
    dense_dim: int,
) -> None:
    """Create Qdrant collections and required payload indexes if they do not exist."""
    from qdrant_client.models import (
        Distance,
        Modifier,
        PayloadSchemaType,
        SparseVectorParams,
        VectorParams,
    )

    existing = {c.name for c in client.get_collections().collections}

    if naive_col not in existing:
        client.create_collection(
            collection_name=naive_col,
            vectors_config=VectorParams(size=dense_dim, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection: {naive_col} (dense={dense_dim})")

    if advanced_col not in existing:
        client.create_collection(
            collection_name=advanced_col,
            vectors_config={"dense": VectorParams(size=dense_dim, distance=Distance.COSINE)},
            sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
        )
        print(f"Created Qdrant collection: {advanced_col} (dense={dense_dim} + bm25 sparse IDF)")

    if cache_col not in existing:
        client.create_collection(
            collection_name=cache_col,
            vectors_config=VectorParams(size=dense_dim, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection: {cache_col} (dense={dense_dim})")

    # Payload indexes are mandatory in Qdrant Cloud for fast metadata filtering
    advanced_indexes = {
        "arxiv_id": PayloadSchemaType.KEYWORD,
        "category": PayloadSchemaType.KEYWORD,
        "section_bucket": PayloadSchemaType.KEYWORD,
        "chunk_type": PayloadSchemaType.KEYWORD,
        "year": PayloadSchemaType.INTEGER,
    }
    for field_name, schema_type in advanced_indexes.items():
        client.create_payload_index(
            collection_name=advanced_col,
            field_name=field_name,
            field_schema=schema_type,
        )

    client.create_payload_index(
        collection_name=naive_col,
        field_name="arxiv_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=cache_col,
        field_name="corpus_version",
        field_schema=PayloadSchemaType.KEYWORD,
    )


def embed_dense_batch_jina(
    texts: list[str],
    *,
    api_key: str,
    model: str,
    output_dim: int,
    batch_size: int = 64,
    rpm_sleep_s: float = 0.25,
) -> list[list[float]]:
    """Generate Jina v3 passage embeddings (Task LoRA + Matryoshka dim=768) in fast batches."""
    import httpx

    all_vectors: list[list[float]] = []
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with httpx.Client(timeout=60.0) as client:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            for attempt in range(1, 7):
                try:
                    resp = client.post(
                        "https://api.jina.ai/v1/embeddings",
                        headers=headers,
                        json={
                            "model": model,
                            "task": "retrieval.passage",
                            "dimensions": output_dim,
                            "truncate": True,
                            "input": batch,
                        },
                    )
                    resp.raise_for_status()
                    data = sorted(resp.json()["data"], key=lambda x: x["index"])
                    if len(data) != len(batch):
                        raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(data)}")
                    all_vectors.extend([[float(v) for v in item["embedding"]] for item in data])
                    break
                except Exception as exc:
                    if attempt == 6:
                        raise RuntimeError(f"Jina embedding batch failed after 6 attempts: {exc}") from exc
                    wait_s = min(4.0 * attempt, 30.0)
                    print(f"  [jina embed retry {attempt}/6] {exc} — sleeping {wait_s:.1f}s", flush=True)
                    time.sleep(wait_s)
            time.sleep(rpm_sleep_s)

    return all_vectors


def embed_dense_batch(
    embed_ctx: dict[str, Any],
    texts: list[str],
    *,
    model: str,
    output_dim: int,
) -> list[list[float]]:
    """Dispatch dense passage embeddings to Jina v3 (default) or Gemini."""
    if embed_ctx["provider"] == "jina":
        return embed_dense_batch_jina(
            texts,
            api_key=embed_ctx["jina_api_key"],
            model=model,
            output_dim=output_dim,
        )

    from google.genai import types

    genai_client = embed_ctx["genai_client"]
    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), 20):
        batch = texts[start : start + 20]
        for attempt in range(1, 7):
            try:
                resp = genai_client.models.embed_content(
                    model=model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=output_dim,
                    ),
                )
                vecs = [list(e.values) for e in resp.embeddings]
                if len(vecs) != len(batch):
                    raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(vecs)}")
                all_vectors.extend(vecs)
                break
            except Exception as exc:
                if attempt == 6:
                    raise RuntimeError(f"Gemini embedding batch failed after 6 attempts: {exc}") from exc
                wait_s = min(10.0 * attempt, 45.0)
                print(f"  [gemini embed retry {attempt}/6] {exc} — sleeping {wait_s:.1f}s", flush=True)
                time.sleep(wait_s)
        time.sleep(2.5)

    return all_vectors


def filter_existing_points(client: Any, collection_name: str, chunks: list[DocumentChunk]) -> list[DocumentChunk]:
    """Skip chunks whose deterministic point_id already exists in Qdrant (incremental upsert)."""
    if not chunks:
        return []
    existing_ids: set[str] = set()
    all_ids = [c.point_id for c in chunks]
    for start in range(0, len(all_ids), 100):
        batch_ids = all_ids[start : start + 100]
        found = client.retrieve(
            collection_name=collection_name,
            ids=batch_ids,
            with_payload=False,
            with_vectors=False,
        )
        existing_ids.update(str(pt.id) for pt in found)
    return [c for c in chunks if c.point_id not in existing_ids]


def upsert_naive_chunks(
    qdrant: Any,
    genai_client: Any,
    collection_name: str,
    chunks: list[DocumentChunk],
    *,
    embed_model: str,
    embed_dim: int,
    window_size: int = 250,
) -> tuple[int, int]:
    from qdrant_client.models import PointStruct

    pending = filter_existing_points(qdrant, collection_name, chunks)
    skipped = len(chunks) - len(pending)
    if not pending:
        return 0, skipped

    uploaded = 0
    total = len(pending)
    for start in range(0, total, window_size):
        window = pending[start : start + window_size]
        vectors = embed_dense_batch(
            genai_client,
            [c.raw_text for c in window],
            model=embed_model,
            output_dim=embed_dim,
        )
        points = [
            PointStruct(id=c.point_id, vector=vec, payload=c.to_payload())
            for c, vec in zip(window, vectors, strict=True)
        ]
        for p_start in range(0, len(points), 64):
            qdrant.upsert(collection_name=collection_name, points=points[p_start : p_start + 64], wait=True)
        uploaded += len(points)
        print(f"  [{collection_name}] {uploaded}/{total} uploaded...", flush=True)
    return uploaded, skipped


def upsert_advanced_chunks(
    qdrant: Any,
    genai_client: Any,
    bm25_model: Any,
    collection_name: str,
    chunks: list[DocumentChunk],
    *,
    embed_model: str,
    embed_dim: int,
    window_size: int = 250,
) -> tuple[int, int]:
    from qdrant_client.models import PointStruct, SparseVector

    pending = filter_existing_points(qdrant, collection_name, chunks)
    skipped = len(chunks) - len(pending)
    if not pending:
        return 0, skipped

    uploaded = 0
    total = len(pending)
    for start in range(0, total, window_size):
        window = pending[start : start + window_size]
        texts = [c.contextual_text for c in window]
        dense_vecs = embed_dense_batch(
            genai_client,
            texts,
            model=embed_model,
            output_dim=embed_dim,
        )
        sparse_vecs = list(bm25_model.embed(texts))

        points = [
            PointStruct(
                id=c.point_id,
                vector={
                    "dense": d_vec,
                    "bm25": SparseVector(
                        indices=s_vec.indices.tolist(),
                        values=s_vec.values.tolist(),
                    ),
                },
                payload=c.to_payload(),
            )
            for c, d_vec, s_vec in zip(window, dense_vecs, sparse_vecs, strict=True)
        ]
        for p_start in range(0, len(points), 64):
            qdrant.upsert(collection_name=collection_name, points=points[p_start : p_start + 64], wait=True)
        uploaded += len(points)
        print(f"  [{collection_name}] {uploaded}/{total} uploaded...", flush=True)
    return uploaded, skipped


def collect_chunks(arxiv_ids: list[str], mode: str) -> tuple[list[DocumentChunk], list[DocumentChunk]]:
    naive_all: list[DocumentChunk] = []
    adv_all: list[DocumentChunk] = []

    for aid in arxiv_ids:
        if mode in ("naive", "both"):
            pypdf_file = PARSED_PYPDF_DIR / f"{aid}.json"
            if pypdf_file.exists():
                doc = json.loads(pypdf_file.read_text(encoding="utf-8"))
                naive_all.extend(chunk_naive_pypdf(doc))
            else:
                print(f"  [warn] Missing pypdf JSON for {aid}")

        if mode in ("advanced", "both"):
            docling_file = PARSED_DOCLING_DIR / f"{aid}.json"
            if docling_file.exists():
                doc = json.loads(docling_file.read_text(encoding="utf-8"))
                adv_all.extend(chunk_advanced_docling(doc))
            else:
                print(f"  [warn] Missing docling JSON for {aid}")

    return naive_all, adv_all


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")

    parser = argparse.ArgumentParser(description="Incremental Qdrant ingestion for ArXivMind.")
    parser.add_argument("--mode", choices=["naive", "advanced", "both"], default="both")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of papers.")
    parser.add_argument("--dry-run", action="store_true", help="Compute chunk statistics without calling APIs.")
    args = parser.parse_args()

    arxiv_ids = load_manifest_ids(limit=args.limit)
    naive_chunks, adv_chunks = collect_chunks(arxiv_ids, args.mode)

    table_chunks = sum(1 for c in adv_chunks if c.chunk_type == "table")
    print(
        f"Chunk summary ({len(arxiv_ids)} papers): "
        f"naive={len(naive_chunks)} chunks | "
        f"advanced={len(adv_chunks)} chunks ({table_chunks} intact tables)"
    )

    if args.dry_run:
        print("Dry run complete — no Qdrant or Gemini API calls made.")
        return 0

    qdrant_url = os.environ.get("QDRANT_URL")
    qdrant_key = os.environ.get("QDRANT_API_KEY")
    provider = os.environ.get("EMBEDDING_PROVIDER", "jina").strip().lower()
    jina_key = os.environ.get("JINA_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not qdrant_url or not qdrant_key:
        print("ERROR: QDRANT_URL and QDRANT_API_KEY must be set in .env", file=sys.stderr)
        return 1
    if provider == "jina" and not jina_key:
        print("ERROR: JINA_API_KEY must be set when EMBEDDING_PROVIDER=jina", file=sys.stderr)
        return 1
    if provider == "gemini" and not gemini_key:
        print("ERROR: GEMINI_API_KEY must be set when EMBEDDING_PROVIDER=gemini", file=sys.stderr)
        return 1

    from fastembed import SparseTextEmbedding
    from qdrant_client import QdrantClient

    embed_dim = int(os.environ.get("EMBEDDING_DIM", os.environ.get("GEMINI_EMBEDDING_DIM", "768")))
    if provider == "jina":
        embed_model = os.environ.get("JINA_EMBEDDING_MODEL", "jina-embeddings-v3")
        embed_ctx: dict[str, Any] = {"provider": "jina", "jina_api_key": jina_key}
    else:
        from google import genai

        embed_model = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
        embed_ctx = {"provider": "gemini", "genai_client": genai.Client(api_key=gemini_key)}

    naive_col = os.environ.get("QDRANT_COLLECTION_NAIVE", "arxiv_naive")
    adv_col = os.environ.get("QDRANT_COLLECTION_ADVANCED", "arxiv_advanced")
    cache_col = os.environ.get("QDRANT_COLLECTION_CACHE", "semantic_cache")
    print(f"Embedding provider={provider} | model={embed_model} | dim={embed_dim}", flush=True)

    qdrant = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=60.0)

    ensure_collections(
        qdrant,
        naive_col=naive_col,
        advanced_col=adv_col,
        cache_col=cache_col,
        dense_dim=embed_dim,
    )

    if args.mode in ("naive", "both") and naive_chunks:
        added, skipped = upsert_naive_chunks(
            qdrant,
            embed_ctx,
            naive_col,
            naive_chunks,
            embed_model=embed_model,
            embed_dim=embed_dim,
        )
        print(f"[{naive_col}] Upserted {added} new chunks (skipped {skipped} unchanged).", flush=True)

    if args.mode in ("advanced", "both") and adv_chunks:
        bm25 = SparseTextEmbedding(model_name="Qdrant/bm25")
        added, skipped = upsert_advanced_chunks(
            qdrant,
            embed_ctx,
            bm25,
            adv_col,
            adv_chunks,
            embed_model=embed_model,
            embed_dim=embed_dim,
        )
        print(f"[{adv_col}] Upserted {added} new chunks (skipped {skipped} unchanged).", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
