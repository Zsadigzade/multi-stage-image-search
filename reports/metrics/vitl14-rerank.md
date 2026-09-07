# ViT-L/14 reranking — measured 2026-09-07. The rule says adopt.

*Protocol: [PART1_PROTOCOL.md](PART1_PROTOCOL.md) §6, pre-registered in `ab4c677` on
2026-08-25, before the collection existed. Not renegotiated. Artifacts:
`runs/phrase-vitl14.json`, `runs/phrase-baseline-for-vitl14.json`,
`runs/caption-vitl14.json`, `runs/caption-baseline-for-vitl14.json`.*

**This file previously said "status: NOT YET MEASURED".** The measurement needed a GPU
session that never happened; it was run instead on this laptop's CPU, over the
re-downloaded val2017 originals that §6's confound control requires, in about
2 hours 20 minutes at 1.55 s/image.

---

## The decision rule, quoted before the numbers

> - **Primary endpoint:** phrase-set P@10 (`single` + `pair` strata).
> - **Secondary:** caption R@1 and R@10.
> - ViT-L/14 reranking is adopted **only if** the paired CI on the primary lies
>   entirely above 0 **and** no secondary CI lies entirely below 0.

## Primary endpoint

P@10 over the 303 `single` and `pair` queries. Paired bootstrap, 10 000 resamples.

| | baseline | + ViT-L/14 | paired delta | 95 % CI |
|---|---|---|---|---|
| **P@10, single + pair** | 29.90 % | **31.49 %** | **+1.58 pp** | **[+0.43, +2.77]** |

**Entirely above zero.** Condition one is met.

## Secondary endpoints

5 000 caption queries, seed 42, same index.

| | baseline | + ViT-L/14 | paired delta | 95 % CI |
|---|---|---|---|---|
| **R@1** | 30.4 % | **35.3 %** | **+4.88 pp** | [+3.64, +6.16] |
| **R@10** | 65.9 % | **70.5 %** | **+4.58 pp** | [+3.44, +5.72] |
| MRR | 0.4212 | **0.4707** | +4.97 pp | [+4.04, +5.94] |
| R@50 | 89.1 % | 89.0 % | −0.10 pp | [−0.22, +0.02] |

Neither secondary CI lies below zero. **Condition two is met.**

**R@50 not moving is the check that the arm is wired correctly.** Reranking reorders a
pool; it cannot change what is in it. A rerank that moved the pool ceiling would be
reaching outside the 50 candidates and the result would be unreadable.

## Verdict

**Adopted under the rule.** Both conditions hold, and this is recorded before any
discussion of what it costs, because the rule was written to decide on accuracy alone.

## Per stratum — and where the win is *not*

| stratum | n | P@10 ceiling | baseline | + ViT-L/14 | delta | 95 % CI |
|---|---|---|---|---|---|---|
| single noun | 63 | 100 % | 86.3 % | **89.8 %** | +3.49 pp | [+0.48, +6.67] |
| head category | 15 | 100 % | 63.3 % | **78.0 %** | +14.67 pp | [+5.33, +23.33] |
| pair | 240 | 87.0 % | 15.1 % | 16.2 % | +1.08 pp | **[−0.13, +2.29]** |

**On pair queries — the workload this project calls its real weakness — there is no
detectable change.** The CI spans zero. The gain is concentrated on single nouns, head
categories and captions: on queries CLIP already handled, ViT-L/14 handles them better;
on the compositional failure, a bigger encoder of the same shape does not help. That is
consistent with the diagnosis already on record, that the pair gap is a property of a
single-vector text embedding rather than of capacity.

## Stage 2 is now a reranker, and can be called one

| | reorders in the top 10 |
|---|---|
| exact cosine (what ships) | 1 of 5 000 captions, 0 of 318 phrases |
| ViT-L/14 | **5 000 of 5 000**, **318 of 318** |

## What it costs

**RAM: +1.9 GB resident, +3.0 GB peak.** Measured on the same machine, one process per
configuration, working set read after the engine finished loading:

| | working set | peak |
|---|---|---|
| `LOAD_RERANK_MODEL=False` | 1 359 MB | 1 771 MB |
| `LOAD_RERANK_MODEL=True` | **3 280 MB** | **4 798 MB** |

**Latency: about +155 ms per query, not the +0.2 ms the evaluator reports.** The
rescoring itself is 0.2 ms mean, 0.4 ms p95 — a dot product over 50 stored vectors. But
the evaluator batch-encodes all 5 000 queries once, up front, and the product cannot:
every search must encode its query with ViT-L/14's text tower as well as B/32's.
Measured back to back on the same loaded machine:

| text encode | mean | median | p95 |
|---|---|---|---|
| ViT-B/32 | 59.9 ms | 60.3 ms | 77.1 ms |
| **ViT-L/14** | **155.6 ms** | 151.3 ms | 189.4 ms |

Both figures are inflated by other work on this machine; the **2.6×** ratio is the
comparison to trust. A text query measured at a host p50 of 78.5 ms would land near
**235 ms**. The README's "about 80 ms" would stop being true.

**Image size: +890 MB** of weights baked in, on top of 4.3 GB.

## What has not been done, and why

**`LOAD_RERANK_MODEL` is still `False` and the container is unchanged.** The rule
decides the finding, and the finding is that reranking works. Turning it on in the
shipped configuration is a separate decision, with three things in it that no
pre-registered accuracy rule was ever going to weigh:

- the deploy target is a **free** Hugging Face Space, and this is +1.9 GB resident with
  a 4.8 GB peak during load;
- it roughly **triples** the headline query latency;
- it rewrites the central claim of a report currently under review — "stage 2 is a
  correctness pass, not a reranker" — which is the sort of thing a supervisor should
  hear before reading it changed.

The work to enable it is on the branch `vitl14-rerank`: the container's
`LOAD_RERANK_MODEL`, and the ViT-L/14 weights baked in beside B/32. Two things that
branch deliberately leaves undone, and a merger has to finish:

- **the image carries no `images_vitl14` collection.** It is built by
  `encode_vitl14.py` and `import_vitl14.py` into `data/chroma_db`, which the Dockerfile
  copies wholesale — so rebuilding after importing is enough, but it has to happen, or
  the reranker falls back to exact cosine and the image is 890 MB heavier for nothing.
- **README §8, TECHNICAL_REFERENCE §5 and SUPERVISOR_REPORT_STAGE2 all argue at length
  that stage 2 is a correctness pass and not a reranker.** That stops being true. One
  of them is submitted, so rewriting them belongs with the decision to merge rather
  than ahead of it.

**Merged on 2026-09-07**, on the operator's instruction. What that leaves outstanding
is unchanged and is now live rather than hypothetical:

- ✅ `data/chroma_db` does now carry `images_vitl14` (5 000 embeddings), and the
  Dockerfile copies it wholesale, so a rebuild picks it up. The image is 890 MB heavier
  and that weight is no longer wasted.
- 🔴 **README §8, TECHNICAL_REFERENCE §5 and SUPERVISOR_REPORT_STAGE2 still say stage 2
  is inert.** In the container it no longer is. One of those documents is submitted.
  They were not rewritten here, because rewriting a submitted report is a decision of
  its own.
- ⚠ On the **host** nothing changes: `backend/.env` carries `LOAD_RERANK_MODEL=False`
  and it is read after the repository's `.env`, so the local server still runs stage 2
  as exact cosine. Only the container reranks. That divergence is now deliberate and
  written down rather than an accident of the working directory.

## Reproducing

```powershell
python scripts/encode_vitl14.py                      # ~2 h 20 min on CPU, from data/val2017/
python scripts/import_vitl14.py data/vitl14_val2017.npz
python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json --save-scores runs/phrase-baseline-for-vitl14.json
python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json --rerank vit-l14 --save-scores runs/phrase-vitl14.json
python scripts/compare_runs.py runs/phrase-baseline-for-vitl14.json runs/phrase-vitl14.json --by-stratum
python scripts/evaluate_retrieval.py --n 5000 --save-scores runs/caption-baseline-for-vitl14.json
python scripts/evaluate_retrieval.py --n 5000 --rerank vit-l14 --save-scores runs/caption-vitl14.json
python scripts/compare_runs.py runs/caption-baseline-for-vitl14.json runs/caption-vitl14.json
```

`images_vitl14` holds 5 000 × 768 unit vectors; `import_vitl14.py` refuses ids that do
not match the `images` collection, a dimension that is not 768, and vectors that are not
L2-normalised.
