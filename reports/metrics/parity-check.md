# Parity — does the evaluator describe the shipped code?

Run 2026-08-25. Protocol: [PART1_PROTOCOL.md](PART1_PROTOCOL.md) §7. Output:
`runs/parity.log`.

## Why this exists

`scripts/evaluate_retrieval.py` queries ChromaDB directly. It never constructs a
`SearchEngine`, never calls `CrossEncoderReranker`, and never goes through
`backend/app.py`. Every accuracy number in this directory therefore describes the
index and the encoder — **not necessarily what a user gets**.

That distinction is not hypothetical here. This project has already shipped a
`top_k` parameter that was accepted by the schema, documented in the README, and
silently discarded by the served path. A benchmark that measures a parallel
implementation of search would reproduce exactly that failure at the level of the
whole pipeline: real numbers, describing code nobody runs.

So the gap is closed rather than noted.

## Method

Fifty caption queries are scored by the evaluator, then the same fifty query
strings are sent through `SearchEngine.search_text(query, top_k=10)`. The top-10
id lists must match exactly, in order.

The comparison is against the evaluator's **stage-2** ranking, because that is what
`SearchEngine` returns by default. Both sides must also agree on templating; the
check refuses to run if `--template` and `settings.PROMPT_TEMPLATE_MODE` differ,
since a silent mismatch there would look like a ranking bug.

## Command

```
python scripts/evaluate_retrieval.py --n 50 --parity 50
```

## Result — verbatim

```
index: 5000 images, sha256 3b4ea1d567a37f2d
caption mode: 50 caption-image pairs (seed 42)
template: off

parity check: 50 queries through SearchEngine.search_text

OK -- top 10 identical on all 50 queries
```

**Passed.** Fifty of fifty queries returned the same ten images in the same order
from both paths.

The evaluator is a faithful stand-in for the served pipeline, so the numbers in
[baseline-caption-eval.md](baseline-caption-eval.md),
[baseline-phrase-eval.md](baseline-phrase-eval.md) and
[prompt-template.md](prompt-template.md) describe what the product does.

## What this does and does not cover

Covered: text search end to end — query encoding, ChromaDB retrieval, stage-2
re-scoring, result ordering, `top_k` truncation.

Not covered:

- image search and `/api/similar`, which take a different entry point;
- heatmap generation, which no accuracy benchmark touches;
- the HTTP layer — rate limiting, validation, serialisation. `scripts/smoke_deploy.py`
  is the gate for those, and it runs against a real deployment from outside the
  process.

The 50-query sample is a spot check, not a proof. It is sized to catch a systematic
divergence (a different pool size, a missing normalisation, a dropped parameter),
which is the failure mode that matters. It would not reliably catch a divergence
affecting one query in a thousand.
