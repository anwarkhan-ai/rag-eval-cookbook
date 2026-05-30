"""Recipe 02: Context precision.

Question
--------
"Of the chunks we retrieved, how many actually contributed to the answer?"

Why it matters
--------------

A retriever can produce technically-correct answers while returning a lot
of noise. Noise costs tokens, raises latency, and pushes the relevant
signal toward the boundary of the model's context window where attention
quality degrades. Context precision catches a regression that pure recall
measurement misses.

What this recipe shows
----------------------

1. A simple token-overlap baseline for per-chunk relevance.
2. A reciprocal-rank-weighted precision-at-k score.
3. Per-example breakdown so you can see which chunks were noise.

Run
---

    python recipes/02_context_precision.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

# --------------------------------------------------------------------------
# Fixtures: each retrieved chunk list is in the order the retriever returned
# it (most relevant first, per its own scoring). The "answer" is what the
# generator produced from those chunks.
# --------------------------------------------------------------------------

FIXTURES: list[dict] = [
    {
        "question": "What is the warranty period for product X?",
        "retrieved_contexts": [
            "Product X carries a standard warranty of 24 months from the date of purchase.",
            "Extended warranty options are available at additional cost.",
            "Product X is shipped from the central distribution centre.",
            "Customer support is available 24/7 by phone and email.",
        ],
        "answer": "Product X has a 24-month warranty from the date of purchase.",
    },
    {
        "question": "Where is product Y manufactured?",
        "retrieved_contexts": [
            "Product Y is manufactured at the company's Iowa facility.",
            "All quality control is handled in-house.",
            "Product Y is available in three colours.",
            "Shipping is free on orders over $500.",
            "The Iowa facility employs 1,200 people.",
        ],
        "answer": "Product Y is manufactured at the Iowa facility.",
    },
    {
        "question": "What payment methods are accepted?",
        "retrieved_contexts": [
            "We accept Visa, Mastercard, and American Express.",
            "Bank transfer is also supported for orders over $10,000.",
        ],
        "answer": (
            "Visa, Mastercard, and American Express are accepted; bank transfer "
            "is also supported for orders over $10,000."
        ),
    },
]


# --------------------------------------------------------------------------
# Token-overlap relevance scoring (same vocabulary as recipe 01).
# --------------------------------------------------------------------------


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "that", "the", "this", "to", "was",
    "were", "will", "with", "any", "or", "but", "if",
}


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _overlap_ratio(answer_tokens: set[str], chunk_tokens: set[str]) -> float:
    if not chunk_tokens:
        return 0.0
    return len(answer_tokens & chunk_tokens) / len(chunk_tokens)


# --------------------------------------------------------------------------
# Recipe results.
# --------------------------------------------------------------------------


@dataclass
class ChunkVerdict:
    rank: int
    chunk: str
    relevance_score: float
    is_relevant: bool


@dataclass
class ContextPrecisionResult:
    question: str
    precision_at_k: float
    reciprocal_rank_weighted: float
    chunk_verdicts: list[ChunkVerdict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "chunk_verdicts": [asdict(cv) for cv in self.chunk_verdicts],
        }


# --------------------------------------------------------------------------
# Scoring.
# --------------------------------------------------------------------------


def evaluate_context_precision(
    answer: str,
    retrieved_contexts: list[str],
    *,
    relevance_threshold: float = 0.30,
) -> ContextPrecisionResult:
    """Score how much of the retrieved context contributed to the answer.

    `precision_at_k` is the fraction of retrieved chunks judged relevant.
    `reciprocal_rank_weighted` emphasises relevance at the *top* of the
    ranked list — a chunk that is relevant but came back in position 5
    counts less than the same chunk at position 1.
    """
    answer_tokens = _content_tokens(answer)
    verdicts: list[ChunkVerdict] = []

    for rank, chunk in enumerate(retrieved_contexts, start=1):
        chunk_tokens = _content_tokens(chunk)
        rel = _overlap_ratio(answer_tokens, chunk_tokens)
        verdicts.append(
            ChunkVerdict(
                rank=rank,
                chunk=chunk,
                relevance_score=rel,
                is_relevant=rel >= relevance_threshold,
            )
        )

    n_relevant = sum(1 for v in verdicts if v.is_relevant)
    precision_at_k = n_relevant / len(verdicts) if verdicts else 0.0

    rrw_numerator = sum(1 / v.rank for v in verdicts if v.is_relevant)
    rrw_denominator = sum(1 / r for r in range(1, len(verdicts) + 1))
    reciprocal_rank_weighted = (
        rrw_numerator / rrw_denominator if rrw_denominator else 0.0
    )

    return ContextPrecisionResult(
        question=answer,  # placeholder, replaced below
        precision_at_k=precision_at_k,
        reciprocal_rank_weighted=reciprocal_rank_weighted,
        chunk_verdicts=verdicts,
    )


# --------------------------------------------------------------------------
# CLI runner.
# --------------------------------------------------------------------------


def main() -> int:
    threshold_precision_at_k = 0.50
    threshold_rrw = 0.60

    print(
        "Context precision evaluation  ·  "
        f"P@k threshold = {threshold_precision_at_k:.2f}  ·  "
        f"RRW threshold = {threshold_rrw:.2f}\n"
    )

    results: list[ContextPrecisionResult] = []
    n_pass = 0
    for ex in FIXTURES:
        result = evaluate_context_precision(
            ex["answer"], ex["retrieved_contexts"]
        )
        result.question = ex["question"]
        results.append(result)

        passed = (
            result.precision_at_k >= threshold_precision_at_k
            and result.reciprocal_rank_weighted >= threshold_rrw
        )
        verdict = "PASS" if passed else "FAIL"
        if passed:
            n_pass += 1

        print(
            f"[{verdict}]  P@k={result.precision_at_k:.2f}  "
            f"RRW={result.reciprocal_rank_weighted:.2f}  Q: {ex['question']}"
        )
        for cv in result.chunk_verdicts:
            marker = "✓" if cv.is_relevant else "✗"
            print(f"    #{cv.rank} {marker} score={cv.relevance_score:.2f}  {cv.chunk}")
        print()

    n_total = len(results)
    mean_pak = sum(r.precision_at_k for r in results) / n_total
    mean_rrw = sum(r.reciprocal_rank_weighted for r in results) / n_total
    print("=" * 60)
    print(f"PASS RATE:                 {n_pass}/{n_total}")
    print(f"MEAN P@k:                  {mean_pak:.3f}")
    print(f"MEAN reciprocal-rank-wt:   {mean_rrw:.3f}")
    print("=" * 60)

    out_path = Path(__file__).parent.parent / "data" / "context_precision_run.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(
        json.dumps([r.as_dict() for r in results], indent=2)
    )
    print(f"\nDetailed results written to: {out_path.name}")

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
