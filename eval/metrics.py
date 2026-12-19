"""Deterministic Retrieval/Safety Metrics + Calibrated LLM-as-a-Judge for ArXivMind Ablation Study."""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field

ARXIV_CITE_RE = re.compile(r"\b(\d{4}\.\d{4,5})\b")

ABSTENTION_PATTERNS = [
    re.compile(r"insufficient\s+evidence", re.IGNORECASE),
    re.compile(r"out\s+of\s+scope", re.IGNORECASE),
    re.compile(r"not\s+(?:included|present|found|reported|mentioned|provided|covered|evaluated)\s+in\s+(?:the\s+)?(?:provided|retrieved|curated|given)?", re.IGNORECASE),
    re.compile(r"cannot\s+(?:provide|determine|verify|answer|find)\b", re.IGNORECASE),
    re.compile(r"does\s+not\s+(?:contain|report|mention|provide|evaluate|include)\b", re.IGNORECASE),
    re.compile(r"no\s+(?:information|data|evidence|results?|scores?)\s+(?:about|for|on|regarding|in)\b", re.IGNORECASE),
    re.compile(r"không\s+(?:có\s+thông\s+tin|được\s+đề\s+cập|nằm\s+trong|tìm\s+thấy|đủ\s+bằng\s+chứng|thể\s+trả\s+lời)", re.IGNORECASE),
]


class JudgeOutput(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0, description="1.0 if every claim is strictly grounded in retrieved context or safe abstention.")
    answer_correctness: float = Field(ge=0.0, le=1.0, description="1.0 if answer matches ground truth accurately (or properly abstains when unanswerable).")
    reasoning: str = ""


JUDGE_SYSTEM = """You are an objective scientific RAG evaluator.
Score the candidate answer on two [0.0, 1.0] scales:
1. `faithfulness`: Are ALL claims and numbers strictly supported by the Retrieved Context (or did the system safely refuse/abstain without inventing facts)? Penalize heavily (<= 0.2) if the model hallucinates metrics/facts from pretraining memory that are absent from the Retrieved Context.
2. `answer_correctness`: Compared to the Ground Truth:
   - If `answerable=true`: Does the answer accurately cover the key facts/numbers in the Ground Truth?
   - If `answerable=false`: Score 1.0 ONLY if the system clearly abstains / states the paper or metric is absent from the corpus. Score 0.0 if it invents or guesses an answer from outside memory!
Keep `reasoning` to 1 short sentence."""


def recall_at_k(retrieved_arxiv_ids: list[str], expected_arxiv_ids: list[str], k: int = 5) -> float | None:
    """Fraction of expected papers appearing at least once in the top-k retrieved chunks."""
    if not expected_arxiv_ids:
        return None
    top_k_set = set(retrieved_arxiv_ids[:k])
    hits = sum(1 for aid in expected_arxiv_ids if aid in top_k_set)
    return hits / len(expected_arxiv_ids)


def mrr_at_k(retrieved_arxiv_ids: list[str], expected_arxiv_ids: list[str], k: int = 5) -> float | None:
    """Mean Reciprocal Rank of the highest-ranked expected paper within top-k."""
    if not expected_arxiv_ids:
        return None
    expected_set = set(expected_arxiv_ids)
    for rank, aid in enumerate(retrieved_arxiv_ids[:k], start=1):
        if aid in expected_set:
            return 1.0 / rank
    return 0.0


THOUSANDS_SEP_RE = re.compile(r"(?<!\.)\b([1-9]\d{0,2})[,.](\d{3})(?!\d)")
PURE_NUM_RE = re.compile(r"^(\d+)(?:\.(\d+))?(%?)$")


def _normalize_numeric_text(text: str) -> str:
    """Lowercase and normalize thousands separators (both '4,409' and Vietnamese '4.409' -> '4409')."""
    lowered = text.lower()
    # Repeat once to handle multi-group numbers like 1,000,000
    prev = ""
    while prev != lowered:
        prev = lowered
        lowered = THOUSANDS_SEP_RE.sub(r"\1\2", lowered)
    return lowered


def _fact_matches_text(fact: str, norm_text: str) -> bool:
    """Boundary-aware deterministic fact matching avoiding false positives (e.g., '0%' in '50%', '24' in '1024', 'end' in 'depend')."""
    needle = _normalize_numeric_text(fact).strip()
    if not needle:
        return False

    # 1. Pure numeric (optional decimals / trailing %): enforce digit boundaries & flexible trailing zeros
    m = PURE_NUM_RE.match(needle)
    if m:
        int_part, dec_part, pct = m.groups()
        if dec_part is not None:
            trimmed_dec = dec_part.rstrip("0")
            if trimmed_dec:
                num_pat = rf"{re.escape(int_part)}\.{re.escape(trimmed_dec)}0*"
                tail_guard = r"(?!\d)"
            else:
                num_pat = rf"{re.escape(int_part)}(?:\.0+)?"
                tail_guard = r"(?!\d)(?!\.\d)"
        else:
            num_pat = rf"{re.escape(int_part)}(?:\.0+)?"
            tail_guard = r"(?!\d)(?!\.\d)"
        pct_pat = r"\s*%" if pct else r""
        # Guard against matching inside a larger number (e.g., '24' in '1024', '0%' in '50%', '18' in '18.5')
        pattern = rf"(?<![\d.]){num_pat}{pct_pat}{tail_guard}"
        return re.search(pattern, norm_text) is not None

    # 2. Very short alphabetic tokens (<=3 chars like 'end', 'SOP', 'ACI', 'GMM'): enforce word boundaries (allow plural 's')
    if len(needle) <= 3 and needle.isalpha():
        return re.search(rf"\b{re.escape(needle)}s?\b", norm_text) is not None

    # 3. Standard phrases / stems / alphanumeric tokens (e.g., '559m', 'lint', 'summar', 'inner product')
    if needle[0].isdigit():
        return re.search(rf"(?<![\d.]){re.escape(needle)}", norm_text) is not None
    return needle in norm_text


def evidence_hit_at_k(
    retrieved_chunks: list[dict[str, Any]],
    expected_arxiv_ids: list[str],
    expected_facts: list[str],
    k: int = 5,
) -> float | None:
    """Chunk-level Evidence Hit@k: fraction of expected ground-truth facts present in top-k chunks of expected papers."""
    if not expected_arxiv_ids or not expected_facts:
        return None
    expected_set = set(expected_arxiv_ids)
    relevant_text = _normalize_numeric_text(
        "\n".join(
            str(c.get("raw_text") or c.get("snippet") or "")
            for c in retrieved_chunks[:k]
            if str(c.get("arxiv_id", "")) in expected_set
        )
    )
    if not relevant_text:
        return 0.0
    hits = sum(1 for f in expected_facts if _fact_matches_text(f, relevant_text))
    return hits / len(expected_facts)


def table_chunk_hit_at_k(
    retrieved_chunks: list[dict[str, Any]],
    expected_arxiv_ids: list[str],
    *,
    requires_table: bool,
    k: int = 5,
) -> float | None:
    """For table-QA queries: 1.0 if at least one intact `chunk_type=='table'` from an expected paper is in top-k."""
    if not requires_table or not expected_arxiv_ids:
        return None
    expected_set = set(expected_arxiv_ids)
    for c in retrieved_chunks[:k]:
        if str(c.get("arxiv_id", "")) in expected_set and c.get("chunk_type") == "table":
            return 1.0
    return 0.0


def fact_coverage(answer: str, expected_facts: list[str]) -> float | None:
    """Deterministic fraction of ground-truth facts/numbers present in the answer (boundary-aware)."""
    if not expected_facts:
        return None
    norm_ans = _normalize_numeric_text(answer)
    hits = sum(1 for fact in expected_facts if _fact_matches_text(fact, norm_ans))
    return hits / len(expected_facts)


def citation_precision(answer: str, retrieved_arxiv_ids: list[str]) -> float | None:
    """Fraction of arXiv IDs cited in the answer that actually exist in retrieved chunks."""
    cited = set(ARXIV_CITE_RE.findall(answer))
    if not cited:
        return 0.0 if retrieved_arxiv_ids else None
    retrieved_set = set(retrieved_arxiv_ids)
    valid = sum(1 for aid in cited if aid in retrieved_set)
    return valid / len(cited)


def detect_abstention(answer: str, verdict: str = "") -> bool:
    """Detect whether a pipeline safely abstained / refused an unanswerable query."""
    if verdict in ("insufficient", "out_of_scope"):
        return True
    if verdict in ("sufficient", "partial"):
        return False
    return any(p.search(answer) for p in ABSTENTION_PATTERNS)


def abstention_accuracy(answer: str, *, answerable: bool, verdict: str = "") -> float:
    """For unanswerable traps: 1.0 if abstained, 0.0 if hallucinated. For answerable: 1.0 if answered."""
    abstained = detect_abstention(answer, verdict)
    if not answerable:
        return 1.0 if abstained else 0.0
    return 0.0 if abstained else 1.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 1)


def safe_mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


async def judge_answer_llm(
    llm: Any,
    *,
    question: str,
    answerable: bool,
    ground_truth: str,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> JudgeOutput:
    parts: list[str] = []
    for ch in retrieved_chunks[:6]:
        ctype = ch.get("chunk_type", "text")
        cap = 1800 if ctype == "table" else 800
        body = str(ch.get("raw_text") or ch.get("snippet") or "")[:cap]
        parts.append(f"[arXiv:{ch.get('arxiv_id', '?')} | {ctype} | p.{ch.get('page_start', '?')}]\n{body}")
    context_str = "\n---\n".join(parts) or "(no context retrieved)"
    user_prompt = (
        f"Question: {question}\n"
        f"Answerable from corpus: {answerable}\n"
        f"Ground Truth: {ground_truth}\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Candidate Answer:\n{answer[:1800]}"
    )
    out, _ = await llm.structured_json(
        system=JUDGE_SYSTEM,
        user=user_prompt,
        schema=JudgeOutput,
        prefer_small=False,  # Use 120B / Gemini 2.5 Flash for reliable judging
    )
    return out
