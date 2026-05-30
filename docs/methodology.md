# Methodology

Most RAG evaluation goes wrong in one of four ways:

1. **Measuring only the final answer.** A "correct-sounding" answer can come from bad retrieval and a confident generator. Without separating retrieval quality from generation quality, you cannot diagnose which one regressed.
2. **Evaluating once and shipping.** A score on the day of release is not a guarantee a week later. Distribution shifts. Index refreshes silently change recall. Prompt updates silently change behaviour.
3. **No anchor questions.** Without a static golden set, every release feels different in subjective testing and you cannot tell whether the differences are real.
4. **No production sample.** Without a rolling sample of real production questions, you cannot tell when the production distribution has diverged from what you originally tuned the system for.

The four recipes operationalise a methodology that handles all four:

## Two axes, two surfaces

```
                  Retrieval                Generation
                  ──────────              ──────────────
Golden set     │  context precision   │  faithfulness
(anchor Qs)    │  (recipe 02)         │  (recipe 01)
                                      │
                                      │  behavioural regression
                                      │  (recipe 03 — anchor-question
                                      │   snapshot diff)
─────────────  ─────────────────────  ─────────────────────────
Rolling        │  drift detection     │  (production answer
production     │  (recipe 04 — embed  │   sampling — out of scope
sample         │   distribution shift)│   for this repository)
```

Read this matrix as: every release should pass recipes 01, 02, 03; every day, recipe 04 should run on a rolling sample to catch silent corpus drift.

## What each recipe answers

### Recipe 01: Faithfulness

> "When the model produces an answer, can every claim in the answer be traced back to a retrieved chunk?"

Faithfulness failures are the single most damaging RAG failure mode. A hallucinated answer that *sounds correct* is worse than no answer at all because users believe it. The recipe runs both the RAGAS faithfulness metric and a simple rule-based fallback so you can detect faithfulness regressions even when the RAGAS-backing LLM is unavailable.

### Recipe 02: Context precision

> "Of the chunks we retrieved, how many actually contributed to the answer?"

A retriever that returns ten chunks where two are relevant and eight are noise will technically produce correct answers most of the time, but the noise:

- costs tokens
- raises generation latency
- pushes signal toward the context window boundary where attention degrades

Context precision catches a regression that pure recall measurement misses. The recipe uses RAGAS's context-precision implementation and adds a token-level overlap baseline for cases where you cannot afford LLM-based evaluation on every release.

### Recipe 03: Behavioural regression

> "Did the release change answers to questions whose answers were not supposed to change?"

A static set of anchor questions with stable expected answers. Run on every release. Diff each answer against the previous snapshot. If the answer materially changed and the change is unintentional, the build fails.

This is the single highest-ROI eval to install in a CI pipeline. It catches:

- Prompt edits that affect anchor behaviour
- Index changes that broke retrieval for known cases
- Model swaps that affect tone or content
- Library upgrades that subtly change embedding behaviour

The recipe implements the harness as a Pytest-style runner with snapshot storage.

### Recipe 04: Drift detection

> "Has the production question distribution shifted away from what the retriever was tuned for?"

A rolling production sample is embedded and compared against the embedding distribution from a reference window. When the cosine-similarity-to-centroid drops below a threshold, or the Wasserstein distance between distributions crosses a threshold, an alert fires.

Drift detection is the early warning. It does not tell you that the system is broken; it tells you that the *world has changed* in a way that should make you re-evaluate.

## What this methodology does not cover

- **Retrieval recall.** All four recipes assume the right answer is reachable. Measuring whether the right answer is reachable at all requires a separate labelled set (annotator-marked relevant chunks per question) and a different recipe shape. Planned for a future recipe.
- **Multilingual.** The recipes use English fixtures. Multilingual evaluation introduces tokenizer effects and embedding-quality differences that deserve their own recipes.
- **Cost-quality Pareto.** Evaluating "what is the cheapest model that still meets the bar" is a strategic question that needs its own workflow. Worth a follow-up recipe.

## How to read the results

Each recipe produces a structured result with:

- A numeric score per metric
- A delta against the previous run (when one exists)
- A pass/fail verdict against a configurable threshold
- An itemised list of failures with enough detail to triage

Treat the deltas as the primary signal. A score of 0.78 is not informative; a delta of -0.12 since last week is.

## See also

- The recipes themselves in `recipes/`
- [Why Your RAG Demo Doesn't Survive Production](https://medium.com/@anwarkhan-ai/why-your-rag-demo-doesnt-survive-production-19195e39001e) — the companion essay
- RAGAS documentation: [docs.ragas.io](https://docs.ragas.io)
