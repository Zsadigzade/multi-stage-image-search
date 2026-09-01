# Part 1 — measurement protocol (pre-registered)

Written 2026-08-25, **before any of the numbers below exist**. This file is committed on
its own so that the decision rules in §5 and §6 can be shown to predate the results they
judge. If a later commit changes a rule in this file, that change is a finding in its own
right and must say what it was and why.

Supersedes §1.2, §1.3, §1.5 and §1.6 of `reports/PARALLEL_WORK_PLAN.md`
(removed from the tree on 2026-09-01, last present at `9c8554c`) where they differ.
The reason for each divergence is given inline.

---

## 1. What is being measured, and why the existing benchmark is not enough

The repo already measures **caption → image** retrieval: one COCO caption per indexed
image, a single correct answer, R@1 / R@5 / R@10 / MRR. That benchmark is doing a real job —
matching the published zero-shot CLIP ViT-B/32 COCO 5k numbers is the evidence the pipeline
is wired correctly, because a subtly broken pipeline lands far below its baseline rather
than slightly off it.

It is not the product's workload. The product receives **short phrases**. Nobody has ever
measured phrase → image retrieval here, so no change to the pipeline can currently be shown
to help a query a demo would actually type. Section 3 builds that benchmark.

## 2. Environment, fixed for every run in this session

| | |
|---|---|
| Machine | local, CPU only — `torch 2.12.0+cpu`, `torch.cuda.is_available() == False` |
| Retrieval encoder | CLIP `ViT-B/32`, weights from `~/.cache/clip/ViT-B-32.pt` |
| Index | `data/chroma_db`, collection `images`, 5000 entries, cosine space |
| Index provenance | Colab-encoded from **full-resolution val2017 originals** (`filepath` metadata reads `/content/coco_val2017/...`), *not* from the local 256 px thumbnails |
| Candidate pool | 50, matching `RETRIEVAL_TOP_K` |
| Seed | 42 everywhere unless a file says otherwise |

Every metrics file in this directory records the exact command, the seed, the index count,
the index id-hash (§7), and wall-clock.

## 3. The phrase benchmark

### 3.1 Ground truth

Relevance comes from COCO **instance annotations**: an image is relevant to a category query
if its instance annotations contain that category. Human-labelled, exact, no string
heuristics.

`instances_val2017.json` is not extracted on disk but is present inside
`data/annotations_raw/annotations_trainval2017.zip`; the generator reads it from the archive
so nothing has to be downloaded.

The alternatives were rejected deliberately. Caption head-noun matching is a string
heuristic with synonym and plural failures. Requiring both a category and a caption mention
biases toward salient objects — it discards images where the annotator saw an object the
caption writer ignored.

### 3.2 Strata

Category relevant-set sizes in val2017 are extremely uneven — measured, not assumed: median
127 images out of 5000, `person` 2693, `toaster` 8. Pooling them would produce a mean
dominated by query difficulty rather than by ranking quality, so the set is stratified and
**the strata are never pooled into a single headline number**.

| Stratum | Content | n |
|---|---|---|
| `single` | the 63 categories with 10 ≤ \|R\| ≤ 200, as bare nouns | 63 |
| `pair` | category pairs co-occurring in 5–60 images, sampled deterministically from the 669 available | ~240 |
| `head` | the 15 categories with \|R\| > 200 (`person`, `chair`, `car`, …) | 15 |

`toaster` (8) and `hair drier` (9) are excluded: too few relevant images for P@10 to behave.

The `head` stratum exists because `person` is the single most likely query a supervisor
types at the demo, and excluding it would leave the most common case unmeasured. It is
reported separately and never averaged with the others — random ranking already scores P@10
near 0.5 on it.

### 3.3 Phrasing of pair queries

Pair queries are phrased as a **conjunction** — `"dog and couch"` — not as a relation —
`"a dog on a couch"`.

The ground-truth rule tests co-occurrence, nothing more. A relational phrasing would assert
a spatial relation that the truth set never checks, so an image with a dog and a couch in
opposite corners would be scored as a hit. The phrasing is chosen to match what the rule can
actually verify.

Query text is stored **without articles** (`"dog and couch"`, not `"a dog and a couch"`).
Two reasons, both decided before any measurement: the templating conditions in §5 wrap the
query string in `"a photo of a {}"`, and an article in the stored text would produce
`"a photo of a a dog and a couch"`; and a bare noun phrase is closer to what a person types
into a search box than a grammatical sentence is. The cost is that a templated pair query
reads slightly ungrammatically (`"a photo of a dog and couch"`). That wrinkle is identical
across all three templating conditions, so it cannot bias the comparison, and it is repeated
in the metrics file.

### 3.4 Metrics — and why not recall

**Recall@K is not reported on the phrase set.** With a median relevant set of 127 images,
recall@10 has a ceiling of 10/127 = 7.9 % for a perfect ranker. The number would be
uninterpretable and would look like a catastrophic failure.

Reported instead, per stratum:

- **P@10** — fraction of the top 10 that are relevant. Headline metric.
- **hit@1** — is the rank-1 result relevant, 0 or 1. The one number comparable in spirit to
  the caption set's R@1.
- **P@5**, and the mean \|R\| of the stratum, so the reader can see how hard the stratum is.

### 3.5 Reproducibility

`scripts/build_query_set.py` regenerates `eval/phrase_queries_v1.json` from the annotations
archive, deterministically, from a fixed seed. Both the generator and the generated file are
committed. A benchmark that cannot be rebuilt from scratch is worth nothing.

## 4. Statistical rule — applies to every comparison in this session

All comparisons run the **identical** queries under both conditions, so they are compared
per query, not mean against mean.

- **Paired bootstrap**, 10 000 resamples over the per-query differences, seed 20260825.
- Report the observed delta and its **95 % CI**.
- **Improved** = CI lower bound above 0. **Regressed** = CI upper bound below 0.
- Anything straddling 0 is reported as **no detectable change** — not as a small win.

This exists because the unpaired 1σ noise floor on caption R@1 at n = 5000 is about 0.65 pp.
A 1 pp move read off two means is inside drift. This project has already been burned once by
exactly that: a tidy "+18.7 ms" measured condition-by-condition was entirely drift, and
interleaved it was +0.5 ms.

Accuracy runs are deterministic given the seed, so the plan's interleaving requirement is a
no-op for them. It still binds on any latency number, which is measured interleaved and
shuffled or not reported.

## 5. Prompt templating — decision rule, fixed in advance

`encode_text()` tokenizes the raw query string; there is no template and no ensemble
anywhere in the repo. Templating is added behind a config flag in `backend/config.py`,
**default off**, and applied inside `CLIPEncoder.encode_text` — not at the call site, which
lives in a file Part 1 does not own. Grad-CAM tokenizes separately and is unaffected.

Three conditions, measured on both benchmarks:

1. `off` — raw query string
2. `single` — `"a photo of {}"`
3. `ensemble` — 7 templates, embeddings averaged then renormalised

The ensemble arm is included because the published CLIP gains come from ensembling; testing
one template alone risks a null result that cannot distinguish "templating does not help"
from "one template was too weak".

**The default flips only if**, under §4: the phrase-set `single`+`pair` P@10 improves, **and**
the caption set does not regress. Otherwise the flag ships off and the result is written up
as measured.

## 6. ViT-L/14 reranking — outcome pre-registered

**Order of operations.** `recall@50` is added to the caption baseline and read *first*. The
stage-1 candidate pool is 50 items, so recall@50 is the hard ceiling on anything stage 2 can
ever win. If R@1 is already close to R@50 there is no headroom and the Colab run is not
worth its GPU time — that finding is itself the answer, and gets written up.

**Decision rule, fixed before the number exists:**

- **Primary endpoint:** phrase-set P@10 (`single` + `pair` strata).
- **Secondary:** caption R@1 and R@10.
- ViT-L/14 reranking is adopted **only if** the paired CI on the primary lies entirely above
  0 **and** no secondary CI lies entirely below 0.
- Adopted or not, `reports/metrics/vitl14-rerank.md` records the added RAM, the added
  per-query latency, and whatever recall the cost bought.
- Any other outcome is a **negative result**. The collection stays buildable,
  `LOAD_RERANK_MODEL` stays effectively off, and stage 2 continues to be described as a
  correctness pass. No iterating until a number moves. Not enabled because it is "close".

A single primary endpoint is stated because adopting on "either set improves" is a
two-endpoint fishing setup that doubles the false-positive rate.

**Confound control.** If the collection is built, the ViT-L/14 encoding must run over
re-downloaded val2017 **originals**. `data/images/` on this laptop is empty and only 256 px
thumbnails survive; encoding L/14 from thumbnails while B/32 was encoded from originals would
confound the experiment permanently and make a null result unreadable.

## 7. Parity — the evaluator is not the product

`scripts/evaluate_retrieval.py` queries ChromaDB directly. It never constructs a
`SearchEngine` and never calls `CrossEncoderReranker`. Its numbers therefore describe the
index and the encoder, not the served path.

This project has already shipped a documented parameter that the served path silently
discarded, so the gap is closed rather than noted: a parity check drives 50 queries through
`SearchEngine.search_text` and asserts the top-10 ids match the evaluator's ranking for the
same queries. The full sweep keeps the fast standalone path, which is what makes a
5000-query run finish in minutes on CPU.

Each metrics file also records a hash of the sorted 5000 index ids, so a later rerun can
prove it ran against the same index rather than inferring it from matching scores.

## 8. Baseline drift gate

The caption baseline must reproduce R@1 30.4 % / R@5 55.0 % / R@10 65.9 % / MRR 0.421 **to
0.1 pp**. Seed 42 fixes both the caption choice and the shuffle, the weights are the cached
`ViT-B-32.pt`, and the index is unchanged, so the run is deterministic and any deviation
means something changed — index, torch, or weights. A deviation is explained before anything
below it is trusted, not absorbed into a tolerance band.

## 9. Deliverables

| File | Content |
|---|---|
| `reports/metrics/baseline-caption-eval.md` | caption baseline, verbatim, incl. recall@50 ceiling and parity check |
| `reports/metrics/baseline-phrase-eval.md` | phrase benchmark baseline, per stratum |
| `reports/metrics/prompt-template.md` | three templating conditions, both benchmarks, paired CIs |
| `reports/metrics/vitl14-rerank.md` | reranker outcome under §6, positive or negative |
| `reports/metrics/image-to-image.md` | §10 protocol and result |
| `eval/phrase_queries_v1.json` | the generated benchmark, committed |

## 10. Image → image

`search_image` / `search_image_url` have never been measured and have no prior number to
beat. Protocol: query with a held-out image's stored embedding, drop the query image from its
own results, and count a result relevant if it shares at least one **non-head** category with
the query image. Report P@10.

The same statistic is also computed under **random ranking** over the same query images.
Without that control the number is uninterpretable — with it, the gap is the finding.

This protocol is weaker than the text one and the report says so: the ground truth is derived
from category overlap rather than authored by a human for that query.
