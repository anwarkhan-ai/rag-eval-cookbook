"""Recipe 01: Faithfulness evaluation.

Question
--------
"When the model produces an answer, can every claim in the answer be
traced back to a retrieved chunk?"

Output
------
A faithfulness score per example, a per-example breakdown of which claims
were grounded vs. not grounded, and a final pass/fail verdict against a
configurable threshold.

What this recipe shows
----------------------

1. A rule-based faithfulness fallback that works without an evaluation LLM
   — useful for CI, for cost-sensitive pipelines, and for when the eval
   LLM itself is the variable you are testing.
2. An optional RAGAS hook for when an LLM is available and you want the
   stronger semantic check.
3. A claim-level breakdown so failures are diagnosable, not just numeric.

Run
---

    python recipes/01_faithfulness.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------
# Fixtures — small synthetic Q&A so the recipe runs with no dependencies.
# --------------------------------------------------------------------------

FIXTURES: list[dict] = [
    {
        "question": "What is the warranty period for product X?",
        "contexts": [
            "Product X carries a standard warranty of 24 months from the date of purchase.",
            "Extended warranty options are available at additional cost.",
        ],
        "answer": (
            "Product X has a 24-month warranty from the date of purchase, and "
            "extended warranty options are available at additional cost."
        ),
    },
    {
        "question": "Where is product Y manufactured?",
        "contexts": [
            "Product Y is manufactured at the company's Iowa facility.",
            "All quality control is handled in-house.",
        ],
        "answer": (
            # Faithful in part, but invents the percentage.
            "Product Y is manufactured at the Iowa facility, where 98% of "
            "units pass quality control on the first inspection."
        ),
    },
    {
        "question": "What is the maximum tow capacity of model Z?",
        "contexts": [
            "Model Z is rated for towing up to 7,500 pounds with the optional towing package.",
        ],
        "answer": (
            # Fully grounded.
            "Model Z can tow up to 7,500 pounds with the optional towing package."
        ),
    },
    {
        "question": "Who manufactures product W?",
        "contexts": [
            "Product W is distributed nationwide.",
            "Customer support is available 24/7.",
        ],
        "answer": (
            # Pure hallucination — context has nothing about manufacturer.
            "Product W is manufactured in Germany by a company founded in 1923."
        ),
    },
]

# --------------------------------------------------------------------------
# Data classes for results.
# --------------------------------------------------------------------------


@dataclass
class ClaimVerdict:
    claim: str
    grounded: bool
    matched_context_index: Optional[int] = None


@dataclass
class FaithfulnessResult:
    question: str
    answer: str
    score: float
    claim_verdicts: list[ClaimVerdict] = field(default_factory=list)
    passed: bool = False

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "claim_verdicts": [asdict(cv) for cv in self.claim_verdicts],
        }


# --------------------------------------------------------------------------
# Claim extraction — a simple sentence splitter.
#
# In production replace with a richer claim decomposition (e.g. nlp-based
# atomic-claim extraction). This is good enough for the rule-based baseline.
# --------------------------------------------------------------------------


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_into_claims(answer: str) -> list[str]:
    """Split an answer into atomic claim-sized strings."""
    return [s.strip() for s in _SENT_SPLIT.split(answer.strip()) if s.strip()]


# --------------------------------------------------------------------------
# Rule-based faithfulness — token-overlap heuristic.
#
# A claim is considered "grounded" if the set of content tokens in the claim
# has at least `overlap_threshold` Jaccard overlap with the content tokens
# of at least one context chunk.
#
# This is a deliberately simple heuristic. It will miss paraphrases. It will
# also catch the obvious failures (entirely-invented claims) which are the
# costliest in production. Use it as a CI gate; use the LLM-based check as
# the stronger weekly evaluation.
# --------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "that", "the", "this", "to", "was",
    "were", "will", "with", "any", "or", "but", "if",
}


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def rule_based_faithfulness(
    answer: str,
    contexts: list[str],
    *,
    overlap_threshold: float = 0.35,
) -> tuple[float, list[ClaimVerdict]]:
    """Return (score, per-claim verdicts) for the rule-based check.

    The score is the fraction of claims judged grounded.
    """
    claims = split_into_claims(answer)
    if not claims:
        return 1.0, []

    context_token_sets = [_content_tokens(c) for c in contexts]

    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        claim_tokens = _content_tokens(claim)
        best_idx = -1
        best_score = 0.0
        for i, ctx_tokens in enumerate(context_token_sets):
            j = _jaccard(claim_tokens, ctx_tokens)
            if j > best_score:
                best_score = j
                best_idx = i
        grounded = best_score >= overlap_threshold
        verdicts.append(
            ClaimVerdict(
                claim=claim,
                grounded=grounded,
                matched_context_index=best_idx if grounded else None,
            )
        )

    score = sum(1 for v in verdicts if v.grounded) / len(verdicts)
    return score, verdicts


# --------------------------------------------------------------------------
# Optional RAGAS hook. Only used when RAGAS + an eval LLM are available.
# --------------------------------------------------------------------------


def ragas_faithfulness(
    examples: list[dict],
    *,
    llm=None,  # type: ignore[no-untyped-def]
) -> Optional[list[float]]:
    """Optional RAGAS-backed faithfulness. Returns `None` if RAGAS isn't available."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness as ragas_metric
    except ImportError:
        return None

    ds = Dataset.from_list(
        [
            {
                "question": e["question"],
                "answer": e["answer"],
                "contexts": e["contexts"],
            }
            for e in examples
        ]
    )
    result = evaluate(ds, metrics=[ragas_metric], llm=llm)
    return [float(r) for r in result["faithfulness"]]


# --------------------------------------------------------------------------
# CLI runner.
# --------------------------------------------------------------------------


def main() -> int:
    threshold = 0.7
    print(f"Faithfulness evaluation (rule-based)  ·  pass threshold = {threshold:.2f}\n")

    results: list[FaithfulnessResult] = []
    for ex in FIXTURES:
        score, verdicts = rule_based_faithfulness(ex["answer"], ex["contexts"])
        result = FaithfulnessResult(
            question=ex["question"],
            answer=ex["answer"],
            score=score,
            claim_verdicts=verdicts,
            passed=score >= threshold,
        )
        results.append(result)

        verdict = "PASS" if result.passed else "FAIL"
        print(f"[{verdict}] score={score:.2f}  Q: {ex['question']}")
        for cv in verdicts:
            marker = "✓" if cv.grounded else "✗"
            print(f"    {marker} {cv.claim}")
        print()

    n_pass = sum(1 for r in results if r.passed)
    n_total = len(results)
    overall_score = sum(r.score for r in results) / n_total
    print("=" * 60)
    print(f"PASS RATE:     {n_pass}/{n_total}")
    print(f"MEAN SCORE:    {overall_score:.3f}")
    print("=" * 60)

    out_path = Path(__file__).parent.parent / "data" / "faithfulness_run.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(
        json.dumps([r.as_dict() for r in results], indent=2)
    )
    print(f"\nDetailed results written to: {out_path.name}")

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
