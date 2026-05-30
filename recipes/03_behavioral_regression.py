"""Recipe 03: Behavioural regression harness.

Question
--------
"Did this release change answers to questions whose answers were not
supposed to change?"

What this recipe shows
----------------------

A snapshot-based regression harness. You curate a small set of "anchor
questions" with expected answers. Every release runs the system on those
questions and diffs the output against a stored snapshot. Material drift
fails the run.

This is the single highest-ROI eval to install in CI. It catches prompt
edits, index changes, library upgrades, and silent model swaps that
would otherwise reach production unnoticed.

What "material drift" means
---------------------------

Three configurable signals:

1. Semantic-similarity drop below `min_similarity` between the new answer
   and the snapshot answer.
2. Length change that exceeds `max_length_delta_ratio` (e.g. new answer
   is 60% longer than the snapshot).
3. New answer contains tokens the snapshot answer did not (configurable
   "forbidden new tokens" rule — useful for catching hallucinated
   entities, model brand names, etc.).

Run
---

    python recipes/03_behavioral_regression.py

The first run writes a snapshot to `data/anchor_snapshot.json`. Subsequent
runs diff against that snapshot. To "approve" a change, delete the
snapshot file and re-run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Optional

# --------------------------------------------------------------------------
# Anchor set. In a real project this lives in a versioned YAML or JSON.
# Curated, small (15-50), high-signal.
# --------------------------------------------------------------------------

ANCHORS: list[dict] = [
    {
        "id": "warranty.product_x",
        "question": "What is the warranty period for product X?",
    },
    {
        "id": "manufacture.product_y",
        "question": "Where is product Y manufactured?",
    },
    {
        "id": "tow_capacity.model_z",
        "question": "What is the maximum tow capacity of model Z?",
    },
    {
        "id": "payment.methods",
        "question": "What payment methods are accepted?",
    },
]


# --------------------------------------------------------------------------
# Stand-in for the system under test. In production this calls the real
# RAG system. Two implementations below — the "stable" version simulates
# a healthy build; the "regressed" version simulates a release that
# silently changed answers. Swap which one is plugged in to see the harness
# trigger.
# --------------------------------------------------------------------------


SystemUnderTest = Callable[[str], str]


def stable_system(question: str) -> str:
    """Stable answers. Snapshot generated from this should pass on rerun."""
    answers = {
        "What is the warranty period for product X?": (
            "Product X has a 24-month warranty from the date of purchase."
        ),
        "Where is product Y manufactured?": (
            "Product Y is manufactured at the company's Iowa facility."
        ),
        "What is the maximum tow capacity of model Z?": (
            "Model Z can tow up to 7,500 pounds with the optional towing package."
        ),
        "What payment methods are accepted?": (
            "Visa, Mastercard, American Express, and bank transfer for orders over $10,000."
        ),
    }
    return answers.get(question, "")


def regressed_system(question: str) -> str:
    """Silently shifted answers. Snapshot from `stable_system` should fail."""
    answers = {
        "What is the warranty period for product X?": (
            "The warranty for product X is two years, manufactured by Acme."  # added entity
        ),
        "Where is product Y manufactured?": (
            "Product Y is manufactured at the company's Wisconsin facility."  # changed fact
        ),
        "What is the maximum tow capacity of model Z?": (
            "Model Z can tow up to 7,500 pounds."  # truncated but factually fine
        ),
        "What payment methods are accepted?": (
            "We accept all major credit cards and wire transfer."  # vaguer
        ),
    }
    return answers.get(question, "")


# --------------------------------------------------------------------------
# Comparison utilities.
# --------------------------------------------------------------------------


def _content_tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text.lower()))


def jaccard_similarity(a: str, b: str) -> float:
    ta = _content_tokens(a)
    tb = _content_tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def length_delta_ratio(snapshot: str, current: str) -> float:
    if not snapshot:
        return 1.0
    return abs(len(current) - len(snapshot)) / len(snapshot)


def new_tokens_introduced(snapshot: str, current: str) -> set[str]:
    return _content_tokens(current) - _content_tokens(snapshot)


# --------------------------------------------------------------------------
# Harness.
# --------------------------------------------------------------------------


@dataclass
class AnchorVerdict:
    id: str
    question: str
    snapshot_answer: str
    current_answer: str
    similarity: float
    length_delta: float
    new_tokens: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_anchors(
    system: SystemUnderTest,
    snapshot: dict[str, str],
    *,
    min_similarity: float = 0.60,
    max_length_delta_ratio: float = 0.50,
    forbidden_new_tokens: Optional[set[str]] = None,
) -> list[AnchorVerdict]:
    forbidden = forbidden_new_tokens or set()
    verdicts: list[AnchorVerdict] = []

    for anchor in ANCHORS:
        snap = snapshot.get(anchor["id"], "")
        current = system(anchor["question"])
        sim = jaccard_similarity(snap, current)
        delta = length_delta_ratio(snap, current)
        new_toks = sorted(new_tokens_introduced(snap, current))

        failures: list[str] = []
        if sim < min_similarity:
            failures.append(
                f"similarity {sim:.2f} < threshold {min_similarity:.2f}"
            )
        if delta > max_length_delta_ratio:
            failures.append(
                f"length-delta {delta:.2f} > threshold {max_length_delta_ratio:.2f}"
            )
        forbidden_hits = sorted(set(new_toks) & forbidden)
        if forbidden_hits:
            failures.append(
                f"introduced forbidden tokens: {forbidden_hits}"
            )

        verdicts.append(
            AnchorVerdict(
                id=anchor["id"],
                question=anchor["question"],
                snapshot_answer=snap,
                current_answer=current,
                similarity=sim,
                length_delta=delta,
                new_tokens=new_toks,
                failures=failures,
            )
        )
    return verdicts


# --------------------------------------------------------------------------
# CLI runner.
# --------------------------------------------------------------------------


def main() -> int:
    snapshot_path = Path(__file__).parent.parent / "data" / "anchor_snapshot.json"
    snapshot_path.parent.mkdir(exist_ok=True)

    # 1. Bootstrap a snapshot if none exists (from the stable system).
    if not snapshot_path.exists():
        print("No snapshot found. Bootstrapping from stable_system...\n")
        snapshot = {a["id"]: stable_system(a["question"]) for a in ANCHORS}
        snapshot_path.write_text(json.dumps(snapshot, indent=2))
        print(f"Snapshot written to: {snapshot_path.name}")
        print("Re-run this script to evaluate against the snapshot.\n")
        return 0

    snapshot: dict[str, str] = json.loads(snapshot_path.read_text())

    # 2. To make the demo interesting, run against the regressed system so
    #    you see the harness detect a problem. In a real project you'd run
    #    against your actual RAG pipeline.
    verdicts = evaluate_anchors(
        regressed_system,
        snapshot,
        min_similarity=0.60,
        max_length_delta_ratio=0.50,
        forbidden_new_tokens={"acme", "wisconsin"},
    )

    n_pass = sum(1 for v in verdicts if v.passed)
    n_total = len(verdicts)

    print("Behavioural regression run\n")
    for v in verdicts:
        status = "PASS" if v.passed else "FAIL"
        print(f"[{status}]  {v.id}")
        print(f"    Q: {v.question}")
        print(f"    snapshot: {v.snapshot_answer}")
        print(f"    current:  {v.current_answer}")
        print(
            f"    similarity={v.similarity:.2f}  "
            f"length_delta={v.length_delta:.2f}  "
            f"new_tokens={v.new_tokens}"
        )
        for failure in v.failures:
            print(f"    ! {failure}")
        print()

    print("=" * 60)
    print(f"PASS RATE: {n_pass}/{n_total}")
    print("=" * 60)

    out_path = Path(__file__).parent.parent / "data" / "behavioral_regression_run.json"
    out_path.write_text(
        json.dumps([v.as_dict() for v in verdicts], indent=2)
    )
    print(f"\nDetailed results written to: {out_path.name}")

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
