# Baseline — caption → image retrieval, all 5000 indexed images

Run 2026-08-25. Protocol: [PART1_PROTOCOL.md](PART1_PROTOCOL.md). Raw per-query
scores: `runs/caption-off.json`. Console output: `runs/caption-off.log`.

## Command

```
python scripts/evaluate_retrieval.py --n 0 --save-scores reports/metrics/runs/caption-off.json
```

| | |
|---|---|
| Seed | 42 |
| Index | `data/chroma_db`, collection `images`, 5000 entries |
| Index id-hash | `sha256 3b4ea1d567a37f2d…` over the sorted 5000 ids |
| Encoder | CLIP ViT-B/32, CPU (`torch 2.12.0+cpu`, CUDA unavailable) |
| Prompt template | `off` (raw query string) |
| Candidate pool | 50 |
| Wall-clock | 304.0 s to encode 5000 captions, 33.5 s to query (6.7 ms/query) |

## Result — verbatim

```
index: 5000 images, sha256 3b4ea1d567a37f2d
caption mode: 5000 caption-image pairs (seed 42)
template: off

CLIP ViT-B/32 on cpu
encoded 5000 queries in 304.0s

queried in 33.5s (6.7 ms/query)

metric           stage 1   + stage 2
------------------------------------
recall@1           30.4%       30.4%
recall@5           55.0%       55.0%
recall@10          65.9%       65.9%
recall@50          89.0%       89.0%
mrr               0.4210      0.4210

stage 2 changed the top 10 for 1/5000 queries (0.0%)
MRR is computed over a 50-candidate pool; misses score 0. recall@50 is the pool
ceiling -- no reranking over this pool can exceed it.
```

## Drift gate: passed

R@1 30.4 % / R@5 55.0 % / R@10 65.9 % / MRR 0.4210 reproduce the previously
recorded numbers exactly, well inside the 0.1 pp gate in protocol §8. Nothing
about the index, the weights or the encoder has moved, so every comparison built
on this baseline is valid.

These figures sit where published zero-shot CLIP ViT-B/32 lands on COCO 5k. That
agreement is the evidence the pipeline is wired correctly — a subtly broken
pipeline (wrong normalisation, mismatched preprocessing, a shuffled id mapping)
lands far below its baseline, not a point off it.

## The new number: recall@50 = 89.0 %

This is the first time the **candidate-pool ceiling** has been measured, and it is
the number that governs whether stage 2 is worth any further work.

Stage 1 retrieves 50 candidates and stage 2 can only reorder them. So for any
reranker, however strong:

- the correct image is somewhere in the pool for **89.0 %** of queries
- stage 1 currently puts it first for **30.4 %**
- the gap, **58.6 pp of R@1**, is what a perfect reranker over this pool could win
- the remaining **11.0 %** is unreachable without widening the pool

There is therefore real headroom, and the ViT-L/14 experiment in protocol §6 is
worth its GPU time. Had R@1 been close to R@50, the reranker question would have
been answered here for free.

## Stage 2 is inert, measured again

Stage 2 changed the top 10 for **1 query in 5000** and moved no metric — every
stage-1 and stage-2 column above is identical. This is the third independent
measurement agreeing:

- this run, 5000 queries, 1 reorder;
- the phrase benchmark, 318 queries, 0 reorders
  ([baseline-phrase-eval.md](baseline-phrase-eval.md));
- Part 3's deployed-container capture, where every `retrieval_score` equalled its
  `rerank_score` to four decimal places across 8 queries and 40 results.

Stage 2 today is exact cosine re-scoring in the same ViT-B/32 space that ChromaDB
already searched. It corrects approximate-nearest-neighbour near-ties, and on this
index the HNSW order is essentially exact already, so it corrects almost nothing.
It is a correctness pass. It is not a reranker and must not be described as one.

## Caveat carried forward

This benchmark measures the index and the encoder, not the served path — the
evaluator queries ChromaDB directly and never builds a `SearchEngine`. The parity
check required by protocol §7 closes that gap and is recorded in
[parity-check.md](parity-check.md).
