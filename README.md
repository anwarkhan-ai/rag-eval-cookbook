# rag-eval-cookbook

> Practitioner recipes for evaluating production retrieval-augmented generation systems. Faithfulness, context precision, behavioural regression, drift detection.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
![Python](https://img.shields.io/badge/python-3.11+-blue.svg)

---

## Why this exists

Most RAG evaluation tutorials measure the wrong thing or measure the right thing wrong. They optimise for a single benchmark, ignore retrieval/generation interaction effects, and skip the *operational* questions that decide whether a RAG system survives production:

- Did the new index hurt faithfulness in any specific class of question?
- Is retrieval precision drifting after a corpus refresh?
- Did the prompt change introduce a behavioural regression on the question types that mattered last month?
- When the latency budget tightens by 30%, which evaluation dimension degrades first?

These are the questions the recipes in this repository help answer. Each recipe is a runnable, opinionated example you can adapt to a real codebase.

---

## What's in here

| Recipe | What it does | Tooling |
|--------|--------------|---------|
| `recipes/01_faithfulness.py` | Detect generated answers that are not grounded in the retrieved context. | RAGAS, custom rule-based fallback |
| `recipes/02_context_precision.py` | Measure how many retrieved chunks actually contributed to the answer. | RAGAS, plus a token-level overlap baseline |
| `recipes/03_behavioral_regression.py` | A golden-set harness that fails CI when a new release silently changes answers to anchor questions. | Pytest-style runner with stable snapshots |
| `recipes/04_drift_detection.py` | Track embedding distribution shift over time so you notice when your corpus is no longer what your retriever was tuned for. | Cosine + Wasserstein on rolling windows |

Each recipe is < 250 lines of code and runs end to end on the included synthetic data.

---

## Quick start

```bash
git clone https://github.com/anwarkhan-ai/rag-eval-cookbook
cd rag-eval-cookbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run any recipe directly
python recipes/01_faithfulness.py
python recipes/02_context_precision.py
python recipes/03_behavioral_regression.py
python recipes/04_drift_detection.py
```

The recipes use small synthetic fixtures in `data/` so you can run them with no external dependencies. Swap the fixtures for your own data to evaluate a real system.

---

## Repository layout

```
rag-eval-cookbook/
├── recipes/
│   ├── 01_faithfulness.py
│   ├── 02_context_precision.py
│   ├── 03_behavioral_regression.py
│   └── 04_drift_detection.py
├── data/
│   └── (synthetic Q&A fixtures used by the recipes)
├── docs/
│   └── methodology.md       # philosophy behind the recipes
├── tests/
└── requirements.txt
```

---

## The methodology in one paragraph

You evaluate RAG along **two independent axes** — retrieval quality and generation quality — and you maintain **two independent test surfaces** — a static golden set that proves the system has not regressed, and a rolling production sample that proves the production distribution has not drifted. The four recipes in this repository give you one runnable example of each of those four quadrants.

For the longer version, read `docs/methodology.md`.

---

## Status

- Recipe 01 (faithfulness): runnable, documented
- Recipe 02 (context precision): runnable, documented
- Recipe 03 (behavioural regression): runnable, documented
- Recipe 04 (drift detection): runnable, documented

PRs welcome — particularly new recipes for retrieval-recall measurement, multilingual evaluation, and cost-quality Pareto frontiers.

---

## Related resources

- [Why Your RAG Demo Doesn't Survive Production](https://medium.com/@anwarkhan-ai/why-your-rag-demo-doesnt-survive-production-19195e39001e) — the data-readiness essay this repository operationalises
- [mcp-enterprise-patterns](https://github.com/anwarkhan-ai/mcp-enterprise-patterns) — companion repository on production MCP server design
- RAGAS: [github.com/explodinggradients/ragas](https://github.com/explodinggradients/ragas)
- DeepEval: [github.com/confident-ai/deepeval](https://github.com/confident-ai/deepeval)

---

## License

[MIT](LICENSE).

---

## Author

**Anwar Khan** — Production AI engineering. [anwarkhan.org](https://anwarkhan.org) · [LinkedIn](https://www.linkedin.com/in/anwar-khan-ai) · [Medium](https://medium.com/@anwarkhan-ai)
