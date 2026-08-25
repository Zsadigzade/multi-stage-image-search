# From Part 1 — measured numbers, for the `<<TBD-P1: …>>` markers

Everything below is measured, on the 5000-image index with id-hash
`sha256 3b4ea1d567a37f2d…`, and traces to a committed run under
`reports/metrics/runs/`. Full write-ups are in `reports/metrics/`.

## Caption → image, all 5000 queries

[baseline-caption-eval.md](../metrics/baseline-caption-eval.md)

| metric | value |
|---|---|
| R@1 | 30.4 % |
| R@5 | 55.0 % |
| R@10 | 65.9 % |
| **R@50 (pool ceiling)** | **89.0 %** |
| MRR | 0.4210 |

The published figures reproduce exactly, so the drift gate passed.

**R@50 is new and worth a paragraph in the report.** Stage 1 retrieves 50
candidates and stage 2 can only reorder them, so 89.0 % is the hard ceiling on any
reranker over this pool while R@1 sits at 30.4 %. That 58.6 pp gap is the honest
answer to "is a stronger stage 2 worth building" — the headroom exists, which is
what justifies the ViT-L/14 experiment rather than any assumption that it will work.

## Short phrases — first ever measurement of the product's real workload

[baseline-phrase-eval.md](../metrics/baseline-phrase-eval.md)

318 queries, ground truth from COCO instance annotations, reported per stratum.
**Recall is not reported here** — the median category covers 127 of 5000 images, so
recall@10 caps at 7.9 % for a perfect ranker and would read as failure. P@10 and
hit@1 instead.

| stratum | n | mean \|R\| | P@10 | hit@1 |
|---|---|---|---|---|
| `single` (one noun, e.g. `dog`) | 63 | 117 | **86.3 %** | 90.5 % |
| `head` (`person`, `chair`, `car`, …) | 15 | 483 | 63.3 % | 73.3 % |
| `pair` (`dog and couch`) | 240 | 18 | **15.1 %** | 25.4 % |

**Do not quote the pooled "all queries" row (P@10 31.5 %).** It is 240 hard pair
queries dragging down 63 easy single ones and means nothing.

Two findings for the limitations section:

- **Composition fails.** Pair queries have a mean relevant set of 18, so ten
  relevant images exist for essentially every one and a perfect ranker scores
  P@10 100 %. Scoring 15.1 % is a genuine inability to combine two terms, not a
  ceiling effect. This is a known property of CLIP's single-vector text embedding,
  now measured on this index rather than assumed.
- **The most likely demo query is not the best-served one.** `person`, `chair` and
  `car` score *worse* than rarer nouns, plausibly because they name things that are
  incidental in a photo rather than what it is about.

## Image → image

[image-to-image.md](../metrics/image-to-image.md)

| condition | P@10 |
|---|---|
| image search | **72.2 %** |
| random ranking control | 3.9 % |

500 query images, query image dropped from its own results. Quote the control
alongside the headline — without it the number is unreadable. The ground truth is
derived (shared non-head COCO category), which is weaker evidence than the text
benchmarks; the write-up says so.

## Prompt templating

[prompt-template.md](../metrics/prompt-template.md)

Measured three conditions (`off`, `"a photo of a {}"`, 7-template ensemble) on both
benchmarks, compared with a paired bootstrap CI. **The default stays off** —
templating did not improve the pre-registered primary endpoint, and the single
template measurably regressed single-noun queries. Full numbers in that file.

## Stage 2

Inert, on a third and fourth independent measurement: **1 reorder in 5000** caption
queries, **0 in 318** phrase queries. Consistent with your container capture where
every `retrieval_score` equalled its `rerank_score` to four decimal places.

Describe it as a correctness pass — exact cosine re-scoring that fixes
approximate-nearest-neighbour near-ties — and never as a reranker.

## ViT-L/14 reranking — no result

[vitl14-rerank.md](../metrics/vitl14-rerank.md)

The pipeline is built and the decision rule was pre-registered in commit `ab4c677`
before any number existed. The measurement needs a Colab GPU session that has not
run. **If a `<<TBD-P1: vitl14>>` marker is still open at report time, the honest
fill-in is "not measured", not a projection.**

## Parity

[parity-check.md](../metrics/parity-check.md)

50/50 queries returned an identical top 10 from the evaluator and from
`SearchEngine.search_text`. The benchmarks describe the shipped path, not a
parallel implementation — which matters given this project's history with `top_k`.

## One note for Part 2

Part 1 added `tests/test_evaluation.py` (18 fast tests covering prompt templating,
the metric scorers, and the paired-comparison guards). That path falls under Part
2's `tests/**` ownership, so: it is a new file, nothing else touches it, and Part 1
will keep maintaining it. Flagging it so a `git add tests/` from your side does not
surprise either of us.
