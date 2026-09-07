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

## Corrected 2026-09-07 — the check was comparing two different rankings

`run_parity` called `rescore(raw)` **with no query embedding**, and `rescore` returns
the raw ChromaDB order unchanged when it has none. So the evaluator side was
**stage 1 only**, while `SearchEngine.search_text` returns **stage 1 + stage 2**.

It went green anyway, from 2026-08-26 to 2026-09-07, because stage 2 reorders roughly one query in
five thousand. **The check could not fail for the reason it exists**: a stage 2 that
mangled every ranking would have left this at 50/50, because the evaluator was never
running stage 2 at all.

Two changes:

- the evaluator now rescores with the query embedding, so both sides do exact cosine
  over the same pool;
- and the check refuses to run when `engine.rerank_mode()` is not `exact-cosine`,
  because the evaluator emulates that one mode. With `images_vitl14` present and
  `LOAD_RERANK_MODEL` on, the two sides would compute different rankings and a
  mismatch would read as a pipeline bug rather than as this check no longer applying.

**Shown to fail.** With `rescore` deliberately scrambled below rank 1, the check
reports the mismatching queries and exits 1. Still 50/50 on the real code.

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
