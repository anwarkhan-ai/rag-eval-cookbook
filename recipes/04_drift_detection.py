"""Recipe 04: Drift detection on the production question distribution.

Question
--------
"Has the production question distribution shifted away from what the
retriever was tuned for?"

Why it matters
--------------

When the world changes — new product launches, seasonal queries, a new
language of users discovering the system — your retriever's tuning
assumptions stop holding. Drift detection is the early warning. It does
not tell you the system is broken; it tells you the inputs have changed
in a way that should make you re-evaluate.

What this recipe shows
----------------------

1. Embed a "reference" sample of questions (the distribution you tuned
   for) and a "current" rolling sample (the production questions now).
2. Compute the centroid of each.
3. Two complementary metrics:
   - Centroid cosine similarity: a coarse "are they pointing the same
     direction" signal.
   - Energy distance (a simple sample-based distributional distance):
     a finer-grained "are the distributions actually different" signal.
4. Threshold-based alert.

Embeddings backend
------------------

By default the recipe uses a deterministic hash-based pseudo-embedding so
the script runs with no external dependencies and is reproducible. Swap
in `sentence-transformers` (commented import) for real embeddings.

Run
---

    python recipes/04_drift_detection.py
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# --------------------------------------------------------------------------
# Fixtures: a reference window and a "current" window with a deliberate
# topic shift, so the recipe demonstrably flags drift.
# --------------------------------------------------------------------------

REFERENCE_QUESTIONS = [
    "What is the warranty period for product X?",
    "Where is product Y manufactured?",
    "What is the maximum tow capacity of model Z?",
    "What payment methods are accepted?",
    "How do I return an item?",
    "When will my order ship?",
    "What is the price of product X?",
    "Is product Y in stock?",
]

CURRENT_QUESTIONS = [
    # Some overlap with reference,
    "What is the warranty period for product X?",
    "Where is product Y manufactured?",
    # Plus a new topic cluster about software/integration — the drift signal.
    "Does product W support the new API integration?",
    "How do I configure single sign-on for the dashboard?",
    "What is the rate limit on the public API?",
    "Can I export usage data in JSON?",
    "Does the system support webhooks?",
    "Is there a Python SDK?",
]


# --------------------------------------------------------------------------
# Embeddings.
#
# Default: a deterministic, dependency-free pseudo-embedding for demo
# reproducibility. Swap for sentence-transformers in production.
# --------------------------------------------------------------------------

EMBEDDING_DIM = 64


def hash_based_embedding(text: str) -> list[float]:
    """Deterministic pseudo-embedding from token hashes. Demo use only."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", text.lower())
    vec = [0.0] * EMBEDDING_DIM
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode()).hexdigest(), 16)
        # Distribute hash bits across the dimensions deterministically.
        rng = random.Random(h)
        bump = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
        for i, b in enumerate(bump):
            vec[i] += b
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# To swap in a real model, replace the function above with:
#
#   from sentence_transformers import SentenceTransformer
#   _model = SentenceTransformer("all-MiniLM-L6-v2")
#
#   def real_embedding(text: str) -> list[float]:
#       v = _model.encode(text)
#       return list(v)


EmbeddingFn = Callable[[str], list[float]]


# --------------------------------------------------------------------------
# Distance metrics.
# --------------------------------------------------------------------------


def _centroid(vectors: list[list[float]]) -> list[float]:
    n = len(vectors)
    if n == 0:
        return [0.0] * EMBEDDING_DIM
    return [sum(v[i] for v in vectors) / n for i in range(len(vectors[0]))]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _pairwise_mean_distance(
    a_vectors: list[list[float]],
    b_vectors: list[list[float]],
) -> float:
    """Mean Euclidean distance between every pair (one from each set)."""
    if not a_vectors or not b_vectors:
        return 0.0
    total = 0.0
    count = 0
    for x in a_vectors:
        for y in b_vectors:
            total += math.sqrt(sum((xi - yi) ** 2 for xi, yi in zip(x, y)))
            count += 1
    return total / count


def energy_distance(
    a_vectors: list[list[float]],
    b_vectors: list[list[float]],
) -> float:
    """Simple sample-based energy distance.

    Larger means the two empirical distributions are more different.
    Bounded below by zero; not normalised to [0, 1].
    """
    mean_ab = _pairwise_mean_distance(a_vectors, b_vectors)
    mean_aa = _pairwise_mean_distance(a_vectors, a_vectors)
    mean_bb = _pairwise_mean_distance(b_vectors, b_vectors)
    return 2 * mean_ab - mean_aa - mean_bb


# --------------------------------------------------------------------------
# Drift report.
# --------------------------------------------------------------------------


@dataclass
class DriftReport:
    centroid_cosine: float
    energy_distance: float
    reference_size: int
    current_size: int
    centroid_alert: bool
    energy_alert: bool

    @property
    def drift_detected(self) -> bool:
        return self.centroid_alert or self.energy_alert

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["drift_detected"] = self.drift_detected
        return d


def evaluate_drift(
    reference: list[str],
    current: list[str],
    *,
    embed: EmbeddingFn = hash_based_embedding,
    centroid_alert_threshold: float = 0.92,
    energy_alert_threshold: float = 0.20,
) -> DriftReport:
    ref_vecs = [embed(q) for q in reference]
    cur_vecs = [embed(q) for q in current]
    ref_centroid = _centroid(ref_vecs)
    cur_centroid = _centroid(cur_vecs)

    sim = cosine_similarity(ref_centroid, cur_centroid)
    ed = energy_distance(ref_vecs, cur_vecs)

    return DriftReport(
        centroid_cosine=sim,
        energy_distance=ed,
        reference_size=len(reference),
        current_size=len(current),
        centroid_alert=sim < centroid_alert_threshold,
        energy_alert=ed > energy_alert_threshold,
    )


# --------------------------------------------------------------------------
# CLI runner.
# --------------------------------------------------------------------------


def main() -> int:
    print("Drift detection run\n")
    print(f"Reference window size: {len(REFERENCE_QUESTIONS)}")
    print(f"Current window size:   {len(CURRENT_QUESTIONS)}\n")

    report = evaluate_drift(REFERENCE_QUESTIONS, CURRENT_QUESTIONS)

    print(f"Centroid cosine similarity: {report.centroid_cosine:.3f}")
    print(f"Energy distance:            {report.energy_distance:.3f}\n")

    if report.drift_detected:
        print("⚠  DRIFT DETECTED")
        if report.centroid_alert:
            print("   - centroid alert: distribution centre has shifted")
        if report.energy_alert:
            print("   - energy alert: sample distributions are materially different")
        print("\nAction: investigate the new topic clusters in the current window")
        print("and decide whether to expand the index, the prompt, or both.")
    else:
        print("OK  No drift detected against current thresholds.")

    out_path = Path(__file__).parent.parent / "data" / "drift_run.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report.as_dict(), indent=2))
    print(f"\nDetailed results written to: {out_path.name}")

    return 0 if not report.drift_detected else 1


if __name__ == "__main__":
    raise SystemExit(main())
