# ViT-L/14 reranking — status: NOT YET MEASURED

**There is no result in this file.** The pipeline to produce one is built and
tested; the measurement needs a Colab GPU session that has not been run. Nothing
below should be read as evidence that ViT-L/14 reranking helps or does not help.

Protocol: [PART1_PROTOCOL.md](PART1_PROTOCOL.md) §6.

## What is settled

**Stage 2 today is inert.** Three independent measurements agree:

| Measurement | Queries | Top-10 reorders |
|---|---|---|
| Caption baseline, all 5000 | 5000 | 1 |
| Phrase benchmark | 318 | 0 |
| Part 3's deployed-container capture | 8 queries / 40 results | 0 (scores equal to 4 dp) |

Stage 2 re-scores ViT-B/32 candidates with exact cosine in the same 512-D space
ChromaDB already searched. It corrects approximate-nearest-neighbour near-ties, and
on this index the HNSW order is essentially exact already, so it corrects almost
nothing. It is a correctness pass, not a reranker.

**The ceiling says the experiment is worth running.** This was checked first,
deliberately, because it costs nothing and could have closed the question for free:

- recall@50 — the candidate pool ceiling — is **89.0 %**
- recall@1 is **30.4 %**
- so the correct image is *in the pool* for 89 % of queries but ranked first for
  30 %

A perfect reranker over this pool could win up to **58.6 pp of R@1**. Had R@1 sat
near R@50, no reranker could have helped and the answer would have been settled
here without a GPU. It does not, so the experiment proceeds.

That headroom is an upper bound on what is *possible*, not a prediction. It is
equally consistent with ViT-L/14 winning nothing.

## What is built

| Piece | Status |
|---|---|
| `notebooks/03_colab_index_vitl14.ipynb` | written, not run |
| `scripts/import_vitl14.py` | written, validates ids/dim/norms before writing |
| `scripts/evaluate_retrieval.py --rerank vit-l14` | written, fails with a clear message while the collection is absent |
| `scripts/compare_runs.py` | written and tested; paired bootstrap CI |

Two design choices worth recording, because both prevent a specific failure:

**The notebook re-downloads the val2017 originals.** `data/images/` is empty; only
256 px thumbnails survive locally. Encoding ViT-L/14 from thumbnails while ViT-B/32
was encoded from full-resolution originals would confound the comparison
permanently — a null result would be unreadable, because a weak reranker and a
downscaled input look identical in the numbers.

**The export is an `.npz`, not a ChromaDB directory.** `data/chroma_db` holds the
live `images` collection. A Drive zip extracted over it would destroy the index the
entire project depends on, and none of it is in git. `import_vitl14.py` adds a
second collection beside the first and refuses to run if the id sets do not match
exactly.

## Decision rule — fixed in advance, restated here

Committed in `ab4c677`, before any number existed:

- **Primary endpoint:** phrase-set P@10, `single` + `pair` strata.
- **Secondary:** caption R@1 and R@10.
- Adopted **only if** the paired bootstrap CI on the primary lies entirely above 0
  **and** no secondary CI lies entirely below 0.
- Adopted or not, this file records the added RAM, the added per-query latency, and
  whatever recall the cost bought. The evaluator already prints the latency.
- Any other outcome is a **negative result**: the collection stays buildable,
  `LOAD_RERANK_MODEL` stays effectively off, and stage 2 keeps being described as a
  correctness pass.
- No iterating until a number moves. Not enabled because it is "close".

A single primary endpoint is stated because adopting on "either benchmark improves"
is a two-endpoint fishing setup that doubles the false-positive rate.

## To finish this

1. Run `notebooks/03_colab_index_vitl14.ipynb` on a T4 (about 8 min, ~15 MB out).
2. Download `vitl14_val2017.npz` from Drive → `ImageSearch`.
3. Locally:

```
python scripts/import_vitl14.py <path>/vitl14_val2017.npz
python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json \
    --rerank vit-l14 --save-scores reports/metrics/runs/phrase-vitl14.json
python scripts/compare_runs.py reports/metrics/runs/phrase-off.json \
    reports/metrics/runs/phrase-vitl14.json --by-stratum
```

Step 3 downloads `ViT-L-14.pt` (~890 MB) on first run for the query side. Only the
text tower runs locally; the image embeddings come from the notebook.

4. Repeat with the caption set for the secondary endpoint.
5. Replace this file with the outcome, positive or negative, and check the startup
   log actually reads `Reranker ready (ViT-L/14 cross-space scoring)` rather than
   assuming the mode switched.

## Until then

Stage 2 is a correctness pass. It must not be called a reranker anywhere in the
report, the README, or the API — including `/api/stats`, which currently advertises
`"rerank_model": "ViT-L/14"` for a model that is not loaded (raised to Part 2 in
`reports/handoff/for-part-2-stats-rerank-model.md`, removed from the tree on 2026-09-01, last present at `9c8554c`).
