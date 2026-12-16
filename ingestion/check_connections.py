r"""Live API connectivity & available-model inspector for ArXivMind.

Queries live `/models` endpoints for Groq, Google Gemini, and Jina AI,
verifies Qdrant Cloud and Langfuse Cloud credentials, and inspects extracted corpus files.
Never prints secret API keys.

Usage:
    .\backend\.venv\Scripts\python.exe ingestion\check_connections.py
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent


def check_groq(client: httpx.Client) -> None:
    print("\n=== 1. GROQ (/openai/v1/models) ===")
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        print("  [SKIP] GROQ_API_KEY not configured.")
        return
    try:
        resp = client.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        resp.raise_for_status()
        models = resp.json().get("data", [])
        active = [m for m in models if m.get("active", True)]
        print(f"  [OK] Connected! {len(active)} active models:")
        for m in sorted(active, key=lambda x: x.get("id", "")):
            mid = m.get("id", "")
            ctx = m.get("context_window", "?")
            owner = m.get("owned_by", "")
            print(f"    - {mid:45s} | ctx={ctx} | owner={owner}")
    except Exception as exc:
        print(f"  [FAIL] Groq error: {exc}")


def check_gemini(client: httpx.Client) -> None:
    print("\n=== 2. GOOGLE GEMINI (/v1beta/models) ===")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        print("  [SKIP] GEMINI_API_KEY not configured.")
        return
    try:
        resp = client.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": key, "pageSize": 100},
        )
        resp.raise_for_status()
        models = resp.json().get("models", [])
        gen_models = []
        embed_models = []
        for m in models:
            name = m.get("name", "").removeprefix("models/")
            methods = m.get("supportedGenerationMethods", [])
            if "embedContent" in methods:
                embed_models.append((name, m.get("inputTokenLimit", "?")))
            elif "generateContent" in methods and ("flash" in name or "pro" in name) and "tts" not in name and "image" not in name:
                gen_models.append((name, m.get("inputTokenLimit", "?"), m.get("outputTokenLimit", "?")))

        print(f"  [OK] Connected! Total models returned: {len(models)}")
        print("  [Generation - Flash/Pro]:")
        for name, in_lim, out_lim in sorted(gen_models):
            print(f"    - {name:42s} | in={in_lim} | out={out_lim}")
        print("  [Embedding - embedContent]:")
        for name, in_lim in sorted(embed_models):
            print(f"    - {name:42s} | in={in_lim}")
    except Exception as exc:
        print(f"  [FAIL] Gemini error: {exc}")


def check_jina(client: httpx.Client) -> None:
    print("\n=== 3. JINA AI (models & rerank probe) ===")
    key = os.environ.get("JINA_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        print("  [SKIP] JINA_API_KEY not configured.")
        return
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    # Try /v1/models first if exposed
    try:
        r_models = client.get("https://api.jina.ai/v1/models", headers=headers)
        if r_models.status_code == 200:
            data = r_models.json()
            items = data.get("data", data) if isinstance(data, dict) else data
            print(f"  [OK] /v1/models returned {len(items)} entries:")
            for item in items:
                mid = item.get("id", str(item)) if isinstance(item, dict) else str(item)
                if "rerank" in mid.lower() or "embed" in mid.lower():
                    print(f"    - {mid}")
        else:
            print(f"  [INFO] /v1/models returned HTTP {r_models.status_code} (probing reranker candidates directly)")
    except Exception as exc:
        print(f"  [INFO] /v1/models probe note: {exc}")

    # Directly verify reranker model candidates with tiny 2-doc request
    candidates = [
        "jina-reranker-v3",
        "jina-reranker-v2-base-multilingual",
        "jina-reranker-m0",
    ]
    for model_name in candidates:
        try:
            r = client.post(
                "https://api.jina.ai/v1/rerank",
                headers=headers,
                json={
                    "model": model_name,
                    "query": "What is Self-RAG?",
                    "top_n": 1,
                    "documents": [
                        "Self-RAG introduces reflection tokens for adaptive retrieval.",
                        "Cooking pasta requires boiling water.",
                    ],
                },
            )
            if r.status_code == 200:
                body = r.json()
                top = body.get("results", [{}])[0]
                score = top.get("relevance_score", "?")
                usage = body.get("usage", {})
                print(f"  [OK] Reranker '{model_name}' works! top_score={score} usage={usage}")
            else:
                print(f"  [NO] Reranker '{model_name}': HTTP {r.status_code} - {r.text[:160]}")
        except Exception as exc:
            print(f"  [FAIL] Reranker '{model_name}': {exc}")


def check_qdrant(client: httpx.Client) -> None:
    print("\n=== 4. QDRANT CLOUD ===")
    url = os.environ.get("QDRANT_URL", "").strip().rstrip("/")
    key = os.environ.get("QDRANT_API_KEY", "").strip()
    if not url or not key or "your-cluster-id" in url:
        print("  [SKIP] QDRANT_URL / QDRANT_API_KEY not configured.")
        return
    try:
        resp = client.get(f"{url}/collections", headers={"api-key": key})
        resp.raise_for_status()
        cols = [c["name"] for c in resp.json().get("result", {}).get("collections", [])]
        print(f"  [OK] Connected to Qdrant! Existing collections ({len(cols)}): {cols}")
    except Exception as exc:
        print(f"  [FAIL] Qdrant error: {exc}")


def check_langfuse(client: httpx.Client) -> None:
    print("\n=== 5. LANGFUSE CLOUD ===")
    pk = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    host = os.environ.get("LANGFUSE_HOST", "https://us.cloud.langfuse.com").strip().rstrip("/")
    if not pk or not sk or pk.startswith("pk-lf-your"):
        print("  [SKIP] Langfuse keys not configured.")
        return
    try:
        resp = client.get(f"{host}/api/public/projects", auth=(pk, sk))
        resp.raise_for_status()
        projects = [p.get("name", p.get("id")) for p in resp.json().get("data", [])]
        print(f"  [OK] Connected to Langfuse ({host})! Projects: {projects}")
    except Exception as exc:
        print(f"  [FAIL] Langfuse error ({host}): {exc}")


def check_local_data() -> None:
    print("\n=== 6. LOCAL EXTRACTED CORPUS DATA ===")
    docling_dir = ROOT_DIR / "data" / "parsed" / "docling"
    pypdf_dir = ROOT_DIR / "data" / "parsed" / "pypdf"
    meta_file = ROOT_DIR / "data" / "corpus_metadata.json"

    docling_files = list(docling_dir.glob("*.json")) if docling_dir.exists() else []
    pypdf_files = list(pypdf_dir.glob("*.json")) if pypdf_dir.exists() else []
    print(f"  data/parsed/docling : {len(docling_files)} JSON files")
    print(f"  data/parsed/pypdf   : {len(pypdf_files)} JSON files")
    print(f"  corpus_metadata.json: {'FOUND' if meta_file.exists() else 'MISSING'}")


def probe_candidates(client: httpx.Client) -> None:
    print("\n=== 7. LIVE PROBE (LATENCY & FREE-TIER QUOTA) ===")
    g_key = os.environ.get("GEMINI_API_KEY", "").strip()
    q_key = os.environ.get("GROQ_API_KEY", "").strip()

    gemini_tests: list[tuple[str, dict]] = [
        ("gemini-2.5-flash", {"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}),
        ("gemini-2.5-flash-lite", {}),
        ("gemini-3.5-flash-lite", {}),
        ("gemini-3.8-flash", {}),
    ]
    for model, extra in gemini_tests:
        t0 = time.perf_counter()
        try:
            r = client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": g_key},
                json={"contents": [{"parts": [{"text": "Reply with only: OK"}]}], **extra},
                timeout=12.0,
            )
            dt = (time.perf_counter() - t0) * 1000
            if r.status_code == 200:
                usage = r.json().get("usageMetadata", {})
                print(f"  [OK] Gemini '{model}': {dt:.0f}ms | usage={usage}")
            else:
                print(f"  [NO] Gemini '{model}': HTTP {r.status_code} ({dt:.0f}ms) - {r.text[:160]}")
        except Exception as exc:
            dt = (time.perf_counter() - t0) * 1000
            print(f"  [TIMEOUT/ERR] Gemini '{model}': ({dt:.0f}ms) {exc}")

    for emb in ["gemini-embedding-2", "gemini-embedding-001"]:
        t0 = time.perf_counter()
        try:
            r = client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{emb}:embedContent",
                params={"key": g_key},
                json={
                    "model": f"models/{emb}",
                    "content": {"parts": [{"text": "Self-RAG reflection tokens"}]},
                    "outputDimensionality": 768,
                },
                timeout=12.0,
            )
            dt = (time.perf_counter() - t0) * 1000
            if r.status_code == 200:
                dim = len(r.json().get("embedding", {}).get("values", []))
                print(f"  [OK] Embedding '{emb}': {dt:.0f}ms | dim={dim}")
            else:
                print(f"  [NO] Embedding '{emb}': HTTP {r.status_code} ({dt:.0f}ms) - {r.text[:160]}")
        except Exception as exc:
            dt = (time.perf_counter() - t0) * 1000
            print(f"  [TIMEOUT/ERR] Embedding '{emb}': ({dt:.0f}ms) {exc}")

    for model in ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]:
        t0 = time.perf_counter()
        try:
            r = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {q_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Reply with only: OK"}],
                    "max_tokens": 16,
                },
                timeout=12.0,
            )
            dt = (time.perf_counter() - t0) * 1000
            if r.status_code == 200:
                hdrs = {k: v for k, v in r.headers.items() if k.startswith("x-ratelimit-limit")}
                print(f"  [OK] Groq '{model}': {dt:.0f}ms | limits={hdrs}")
            else:
                print(f"  [NO] Groq '{model}': HTTP {r.status_code} ({dt:.0f}ms) - {r.text[:160]}")
        except Exception as exc:
            dt = (time.perf_counter() - t0) * 1000
            print(f"  [TIMEOUT/ERR] Groq '{model}': ({dt:.0f}ms) {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="Send tiny test prompts to verify latency & quota.")
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    check_local_data()
    with httpx.Client(timeout=25.0) as client:
        if args.probe:
            probe_candidates(client)
        else:
            check_groq(client)
            check_gemini(client)
            check_jina(client)
            check_qdrant(client)
            check_langfuse(client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
