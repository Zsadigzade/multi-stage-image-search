# Multi-Stage Image Search — Technical Reference

> **Purpose.** One document that explains what this system is, how each part
> works, what has been measured, what has *not*, and the answers to the technical
> questions a reviewer is likely to ask. Written to be defended out loud.
>
> Companion documents: [`../README.md`](../README.md) is how to run it.
> [`SUPERVISOR_REPORT_STAGE1.md`](SUPERVISOR_REPORT_STAGE1.md) and
> [`SUPERVISOR_REPORT_STAGE2.md`](SUPERVISOR_REPORT_STAGE2.md) are the staged
> submissions. [`metrics/PART1_PROTOCOL.md`](metrics/PART1_PROTOCOL.md) is the
> pre-registered measurement protocol.
>
> Every number below is a measurement with a file behind it. Where something is
> assumed rather than measured, it says so.

---

## Contents

1. [The claim in one paragraph](#1-the-claim-in-one-paragraph)
2. [How to see it work in two minutes](#2-how-to-see-it-work-in-two-minutes)
3. [Architecture](#3-architecture)
4. [Stage 1 — retrieval](#4-stage-1--retrieval)
5. [Stage 2 — re-scoring, and why it is not a reranker](#5-stage-2--re-scoring-and-why-it-is-not-a-reranker)
6. [Stage 3 — explainability](#6-stage-3--explainability)
7. [How accuracy was measured](#7-how-accuracy-was-measured)
8. [The results](#8-the-results)
9. [The candidate-pool ceiling](#9-the-candidate-pool-ceiling)
10. [Speed](#10-speed)
11. [The API](#11-the-api)
12. [Testing](#12-testing)
13. [What this system does not do](#13-what-this-system-does-not-do)
14. [Anticipated questions](#14-anticipated-questions)
15. [Reproducing every number](#15-reproducing-every-number)
16. [File map](#16-file-map)

---

## 1. The claim in one paragraph

You type a description. The system ranks 5 000 MS-COCO images by how well they
match, on a laptop with no GPU, in about 80 ms (measured host p50 78.5 ms,
metrics/container-vs-host-latency.md). You can then ask *why* it picked
any single result and get a saliency map over that image showing which regions
drove the match — and that map changes when the query changes, which is the part
that is easy to fake and was specifically verified. It also accepts an uploaded
photo or an image URL as the query instead of text; those are ranked by **DINOv2
ViT-B/14**, and explained by it too, in the space that ranked them.

**What it does not claim:** it does not train or fine-tune anything. CLIP
ViT-B/32 and DINOv2 ViT-B/14 are both used zero-shot. The engineering
contribution is the retrieval system, the explainability layer, and the
measurement discipline around them — not a new model.

That distinction is deliberate and is the reason the accuracy numbers are
trustworthy: matching the *published* zero-shot CLIP baseline on COCO 5k is the
evidence that indexing and querying are wired correctly. A pipeline with a subtle
bug — wrong normalisation, mismatched preprocessing, a drifted checkpoint — lands
far below its baseline, not slightly beside it.

---

## 2. How to see it work in two minutes

```
RUN_ME.bat          (double-click; needs only Python)
```

It checks Python, checks the index exists *and is non-empty*, checks the port is
free, starts the backend, waits for `/api/health`, and opens the browser. **It
refuses to start on a problem rather than starting into a broken state** — an
empty index produces a UI that looks fine and returns nothing, which is worse
than an error.

Then:

| Try | Expect |
|---|---|
| `a dog` | dogs, immediately |
| `dog and couch` | noticeably worse — see [§8](#8-the-results), this is a real, measured weakness |
| click any result → **Why this?** | heatmap over that image |
| search something else, same image | a **different** heatmap |
| upload a photo | visually similar images |

`frontend/dist` is committed, so Node is not required — one process, one port,
one prerequisite.

---

## 3. Architecture

```
    query text                     ┌──────────────────────────────┐
         │                         │ built once, offline (Colab)  │
         ▼                         │  5 000 images                │
  ┌─────────────┐                  │  → CLIP ViT-B/32             │
  │ CLIP text   │                  │  → 512-D unit vectors        │
  │ ViT-B/32    │                  │  → ChromaDB (HNSW, cosine)   │
  └──────┬──────┘                  └──────────────┬───────────────┘
         │ 512-D query vector                     │
         ▼                                        ▼
  ┌────────────────────────────────────────────────────────┐
  │ STAGE 1  ChromaDB approximate nearest neighbour        │
  │          RETRIEVAL_TOP_K = 50 candidates               │  ~92 ms
  └───────────────────────────┬────────────────────────────┘
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ STAGE 2  exact cosine over those 50, same 512-D space  │  ~0.3 ms
  │          (a correctness pass — see §5)                 │
  └───────────────────────────┬────────────────────────────┘
                              ▼
                     top 24 results to the UI
                              │
                              │  only when the user clicks "Why this?"
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ STAGE 3  saliency on the vision transformer,           │  ~300 ms
  │          conditioned on the query text                 │  for ONE image
  └────────────────────────────────────────────────────────┘
```

**The important structural facts:**

- **Image inference happens once, offline.** A text search does zero image
  forward passes; it encodes one short string and does a vector lookup. That is
  why it runs on a CPU laptop at all.
- **Stage 3 is on demand, per image.** It is the expensive stage (~300 ms) and it
  never runs during a search. Only when a user asks about one specific result.
- **The index is built on a GPU (Google Colab) and shipped as a file.** The
  laptop never encodes 5 000 images.

| Layer | Choice |
|---|---|
| Retrieval encoder, text | CLIP ViT-B/32, 512-D |
| Retrieval encoder, images | DINOv2 ViT-B/14, 768-D, its own collection |
| Vector store | ChromaDB, persistent, HNSW, cosine space |
| Stage 2 | exact cosine, same space (or ViT-L/14 if that collection exists) |
| Explainability, text | gradient x activation at 75 % of vision-transformer depth |
| Explainability, images | DINOv2 patch similarity to the query image, 16×16 |
| Backend | FastAPI, Python 3.11 in the container |
| Frontend | React 18 + Vite + Tailwind + TanStack Query |
| Corpus | MS-COCO val2017, 5 000 images |

---

## 4. Stage 1 — retrieval

The query string is tokenised and encoded by CLIP's text tower into a 512-D
vector, L2-normalised. ChromaDB is configured with `hnsw:space = "cosine"`, so
the nearest-neighbour search over the 5 000 stored image vectors is a cosine
search. It returns `RETRIEVAL_TOP_K = 50` candidates.

Two details that matter:

**Both sides are unit-normalised, so cosine similarity is a dot product.** The
stored image vectors were normalised at index time in the Colab notebook, and the
query vector is normalised at query time. If either had been skipped the ranking
would be dominated by vector magnitude rather than direction.

**HNSW is approximate.** It is a navigable-small-world graph, not an exhaustive
scan. It trades a small amount of recall for a large amount of speed. This is
exactly why stage 2 exists, and it is also why the exact-search measurement in
[§9](#9-the-candidate-pool-ceiling) scores fractionally *higher* than the
production path.

**Prompt templating is off, and that was a measurement, not a default.** CLIP was
trained on captions, so the published zero-shot results wrap queries as
`"a photo of a {}"`. Both a single template and a 7-template ensemble were tested
on both benchmarks as paired samples. Neither improved the primary endpoint, the
single template *regressed* single-noun P@5 by 3.17 pp with a confidence interval
clear of zero, and the ensemble costs 7 text encodes per query.
`PROMPT_TEMPLATE_MODE = "off"`. Evidence:
[`metrics/prompt-template.md`](metrics/prompt-template.md).

---

## 5. Stage 2 — re-scoring, and why it is not a reranker

**This is the single most important thing to get right when describing the
system, because the obvious description of it is false.**

`CrossEncoderReranker` picks one of two modes at startup:

| Mode | When | What it does |
|---|---|---|
| `exact-cosine` | default | re-scores the 50 candidates with exact cosine in the **same** ViT-B/32 512-D space |
| `vit-l14` | only if a ChromaDB collection named `images_vitl14` exists | encodes the query with ViT-L/14 and scores against 768-D embeddings — real reranking |

The system runs in `exact-cosine`. In that mode stage 2 re-scores vectors that
were *already* ranked in the same space by the same model. It cannot know
anything stage 1 did not. The only thing it can fix is a near-tie that HNSW's
approximation put in the wrong order.

**Measured, not argued:**

- over **5 000** caption queries it changed the top 10 for **1** query
- over **318** phrase queries it changed the top 10 for **0**
- it moved **no metric on either benchmark** — every stage-1 and stage-2 column
  in [§8](#8-the-results) is identical

So it must never be reported as a reranker, and the API must never claim one is
loaded when one is not (see [§14](#14-anticipated-questions), Q9).

**Then why keep it?** Three honest reasons:

1. It costs about **0.3 ms** — measured against ~92 ms of retrieval.
2. It is the correct thing to do as the index grows. At 5 000 vectors HNSW is
   nearly exact, so there is almost nothing to fix. At 100 000 the approximation
   starts costing real recall and this pass starts earning its place.
3. It is the seam where a real reranker plugs in. The ViT-L/14 path is written
   and tested; it activates the moment the second collection exists.

---

## 6. Stage 3 — explainability

**Three mechanisms, chosen by what the query was.** `/api/stats` reports which one
ran, with its own grid and its own measured localisation, because one entry
describing "the heatmap" was false on half the paths.

| query | mechanism | model | grid |
|---|---|---|---|
| text | gradient × activation | CLIP ViT-B/32 | 7×7 |
| an image (upload, URL, *find similar*) | patch similarity to the query image | DINOv2 ViT-B/14 | 16×16 |
| none | CLS-to-patch attention | CLIP ViT-B/32 | 7×7 |

### With a query: gradient x activation (`get_query_conditional_attention`)

1. Encode the image and the query, normalise both.
2. Compute their cosine similarity — a single scalar.
3. Call `.backward()` on it.
4. Score each image patch by **gradient × activation** at one transformer block.

Because the gradient originates from *this* query, a different query produces a
different map. That is the entire point of the feature.

**Two things here are easy to get wrong, and both are handled explicitly in the
code:**

- **The layer must be in the middle of the network.** `GRADCAM_DEPTH = 0.75`.
  CLIP keeps only the CLS token at the end, so at the final block the patch
  tokens feed nothing downstream and their gradient is *exactly zero* — a
  completely empty map. Early blocks are noise. Around 75 % depth the map points
  at the right object. This was tuned on COCO images and the reasoning is
  recorded in the source.
- **The map is drawn onto the crop the model was given, not the whole image.**
  CLIP preprocesses with `Resize(224)` then `CenterCrop(224)`, so on a 640×426
  image the 7×7 grid describes the middle 66.6 % of the width. Until 2026-09-01
  the grid was resized to the full image, displacing the rightmost patch by
  92 px on a landscape photo and by nothing at all on a square one — which is why
  the symptom appeared on only some results. Fixing the mapping was worth
  **+7.8 pp of pointing-game hit rate, CI [+5.3, +10.5]**.
- **A map with nothing positive in it is not rendered.** Min-max normalising
  signed values painted the *least negative* patch red, so a query matching no
  part of an image produced a confident, inverted overlay. `is_informative`
  rejects that case and the flat case; the API then returns the plain picture with
  `localised: false` and a sentence saying why.
- **It is not Grad-CAM, and is no longer called that.** Channel-weighted Grad-CAM
  proper was implemented and measured against gradient × activation on the same
  1200 objects under a pre-registered rule. It won nothing — +0.8 pp,
  CI [−3.5, +5.2] — and lost 3.5 pp on medium objects, so it does not ship and
  `/api/stats` reports `"method": "gradient x activation"` under `heatmap.text`.

### With an image query: patch similarity (`patch_similarity`)

An image query is ranked by DINOv2, so it is explained by DINOv2. Each patch of
the result is scored against the embedding of the **query image**, and the scores
are mean-centred. The query image reaches the endpoint through `query_refs`, a
capped content-addressed store: the search returns an opaque `query_ref` and the
heatmap request hands it back, so nothing is re-decoded or re-fetched, and an
upload still never enters the index.

Measured under its own pre-registered protocol, because the text protocol queries
by category *name* and cannot score a model with no text tower — see
[§8](#8-the-results). **Its geometry is not CLIP's**: DINOv2 resizes the short
side to 256 and centre-crops 224, discarding a border on all four sides, where
CLIP resizes to 224 and crops only the long axis. The renderer takes a `Geometry`
— grid, input size and resize together — rather than a model name, so this cannot
be got wrong by passing the wrong string.

### Without a query: attention rollout (`get_image_attention`)

Fallback, and used when no query is supplied. It is an attention **rollout**, not a
single layer: the CLS-to-patch weights are captured from every block, each is added to
the identity and row-normalised, and the results are multiplied together, so the map
accounts for how attention propagates through the whole stack. The heading has said
"rollout" throughout; this paragraph said "last layer" until 2026-09-07. **Measured at 51.0 % against a 50.4 %
random-patch control on large objects** — it carries almost no information about
any query, which is why an image query is no longer answered with it.

Getting the weights out required a non-obvious trick: CLIP's attention blocks
call PyTorch's `MultiheadAttention` with `need_weights=False`, which discards the
weights *inside* the call, so a normal forward hook only ever sees `None`. The
code temporarily swaps each block's `attn.forward` for a wrapper that turns
`need_weights` back on, runs the pass, and restores the originals.

### How we know the map is not decorative, and what that check cannot tell us

This feature previously returned a convincing picture while **ignoring its query
entirely**, and survived for months because a plausible-looking image was
accepted as evidence.

Three checks now stand behind it, and each covers a gap the others cannot:

1. **It changes with its input.** `scripts/smoke_deploy.py` requests a map for the
   *same image* under *two different queries* over real HTTP and asserts the bytes
   differ. A query-independent implementation fails immediately.
2. **It points at the right thing.** The pointing game against COCO boxes,
   [§8](#8-the-results), with a random-patch control per stratum.
3. **The query is worth something.** Scored with a deliberately *mismatched*
   exemplar over 300 objects, the DINOv2 map drops from **34.0 % to 8.7 %** — the
   query is worth **+25.3 pp**, so the map is not merely marking whatever dominates
   the image.

**None of the three sees the map as a picture, and that has cost real defects.**
Check 1 passed throughout the months the overlay was drawn 92 px from where the
model looked, because two queries on one image are displaced identically. Checks 2
and 3 read the **single hottest patch of 256** and are silent about the other 255,
so three separate rendering defects passed them while the picture was visibly
wrong: a quality gate that refused every DINOv2 overlay and served an unmarked
photograph, a fixed blend opacity that tinted the whole crop, and a display scaled
from zero rather than from the map's own distribution, which painted every
above-average patch. Each of those is invariant under `argmax`.

**The general rule, which applies well beyond this feature: a plausible-looking
output is not evidence that a feature works — assert that the output changes when
its input changes. And its converse, which cost more: a scalar computed from one
point of an artefact cannot validate the artefact. Render one and look at it.**

---

## 7. How accuracy was measured

**Two benchmarks, because they answer different questions.** The protocol was
written and committed *before* the numbers existed —
[`metrics/PART1_PROTOCOL.md`](metrics/PART1_PROTOCOL.md).

### Benchmark A — captions

Every COCO image has five human-written captions. Take one caption per image
(seed 42), use it as the query, and check whether that caption's own image comes
back. 5 000 queries, exactly one correct answer each, so **Recall@K and MRR are
meaningful**.

This benchmark's job is *correctness verification*: landing on the published
zero-shot CLIP ViT-B/32 COCO 5k numbers is how we know the pipeline is wired
right.

### Benchmark B — phrases

318 short queries in three strata —
[`eval/phrase_queries_v1.json`](../eval/phrase_queries_v1.json), built by
[`scripts/build_query_set.py`](../scripts/build_query_set.py).

**This is what the product actually receives.** Nobody types a 20-word caption
into a search box. Until this benchmark existed, no change to the pipeline could
be shown to help a query a demo would really use.

**Recall is deliberately not reported here.** Relevance is set-valued: the median
COCO category covers 127 of the 5 000 indexed images, which caps Recall@10 at
**7.9 %** even for a *flawless* ranker. Reporting it would look like catastrophic
failure while measuring nothing. Precision@K and hit@1 are reported instead, **per
stratum and never pooled** — pooling a 240-query stratum scoring 15 % with a
63-query stratum scoring 86 % produces a single number that describes neither.

### The parity check

The evaluator queries ChromaDB directly, which means it could silently be
measuring a *parallel implementation* rather than the product. So 50 queries are
also driven through the real `SearchEngine` and the top 10 must match.

**They match, 50 / 50.** Without that check the numbers would describe something
other than the thing being shipped.

---

## 8. The results

### Captions — 5 000 queries, seed 42

| Metric | Stage 1 | + Stage 2 |
|---|---|---|
| Recall@1 | 30.4 % | 30.4 % |
| Recall@5 | 55.0 % | 55.0 % |
| Recall@10 | 65.9 % | 65.9 % |
| Recall@50 | 89.0 % | 89.0 % |
| MRR | 0.4210 | 0.4210 |

Stage 2 changed the top 10 for **1 of 5 000** queries. The columns are identical
because stage 2 does essentially nothing here — that is the finding, not a
formatting accident.

### Phrases — 318 queries, per stratum

| Stratum | n | mean \|R\| | P@10 ceiling | P@10 | hit@1 |
|---|---|---|---|---|---|
| single noun (`dog`, `pizza`) | 63 | 117 | 100 % | **86.3 %** | 90.5 % |
| head category (`person`, `car`) | 15 | 483 | 100 % | 63.3 % | 73.3 % |
| pair (`dog and couch`) | 240 | 18 | **87.0 %** | **15.1 %** | 25.4 % |

**The ceiling column is not decoration.** P@10 divides by 10 however few relevant
images a query has, and `PAIR_MIN` is 5, so **97 of the 240 pair queries — 40.4 % —
cannot reach 100 %**. The mean \|R\| of 18 hides that completely; this document
previously quoted it as evidence a perfect ranker would score 100 % on the stratum.
Corrected 2026-09-07, and `evaluate_retrieval.py` now prints the column so it cannot
be dropped again. The conclusion is unchanged: 15.1 % against a reachable 87.0 % is a
failure to compose, not a ceiling effect.

Stage 2 reordered **0 of 318**.

**The 71-point gap between single-noun and pair queries is the system's real
weakness, and it is a property of CLIP, not of this implementation.** CLIP's text
encoder behaves substantially like a bag of words: it knows "dog" and it knows
"couch", but it does not reliably represent *both together*. This is a documented
limitation of contrastive image-text models and it is the largest single
improvement opportunity in the project.

### Image-to-image — 500 query images

**DINOv2 ViT-B/14 answers these, and CLIP no longer does.** Same 500 queries, same
seed, same exclusions; only the embedding space differs.

| space | P@10 | control |
|---|---|---|
| CLIP ViT-B/32 image tower | 72.2 % | 3.9 % |
| **DINOv2 ViT-B/14** | **80.9 %** | 3.9 % |

Paired difference **+8.7 pp, 95 % CI [+6.6, +10.8]** over 10 000 resamples. The
rule was registered in `2bb7485` before the first DINOv2 vector existed, and the
CLIP arm reproduced its published figure exactly, which is what says the harness
did not move. `metrics/dinov2-image-search.md`.

The control is quoted *with* both and should never be dropped. Ground truth here
is derived (shared non-head COCO category) rather than authored, so without a
control the reader has no scale to judge 80 % against.

**The two image scores are not the same quantity.** Two unrelated COCO photographs
score **0.467** in CLIP's image space and **0.013** in DINOv2's, so the score
anchors were re-measured in the space that now answers image queries.

### Saliency localisation — pointing game over 1 200 COCO objects

Does the hottest patch fall inside a ground-truth box of the queried category?
**Never read a hit rate without its control**: 17.5 % is 11× chance and 80.5 % is
1.6×, so read apart, the ordering inverts.

| stratum | control | text map, CLIP 7×7 | image map, DINOv2 16×16 |
|---|---|---|---|
| small (<5 % area) | 1.5 % | 17.5 % | 25.0 % |
| medium (5–20 %) | 10.8 % | 59.0 % | 49.0 % |
| large (>20 %) | 50.4 % | 80.5 % | 81.5 % |

**The two columns are not comparable to each other.** One protocol points with a
word and the other with a picture; they are two different questions asked of two
different models. That the image map reaches 25.0 % on small objects where the
text map reaches 17.5 % is **not** evidence that DINOv2 explains better.

The image map's own registered comparison is against what it replaced — CLIP's
unconditional attention on that path — where it gains **+27.5 pp, CI [+23.2,
+31.8]** on the reporting half. `metrics/dino-saliency.md`.

**A rejected arm is recorded there too.** Scoring each patch against the query's
*patches* rather than its summary embedding gives a map 2.04× more concentrated —
visibly tidier — and drops localisation to **16.8 %**, below its own control on
two strata, because a max over the query's patches matches the query's own
background. It does not ship.

---

## 9. The candidate-pool ceiling

Stage 1 retrieves 50 candidates. Stage 2 can only *reorder* them. Therefore
**Recall@50 bounds what any reranker could ever achieve** — an image outside the
pool cannot be promoted into the top 10 by anything.

For a long time "Recall@50 = 89.0 % is the ceiling" was quoted as if it were a
property of the model. It is not. It is a property of the **pool size**, which is
a configuration value. Measured across the range:

![Recall@K ceiling curve](metrics/recall-ceiling-curve.png)

| K | Recall |
|---|---|
| 1 | 30.6 % |
| 5 | 55.2 % |
| 10 | 66.2 % |
| 20 | 77.4 % |
| **50** *(pool today)* | **89.4 %** |
| 100 | 96.0 % |
| **200** | **98.7 %** |
| 500 | 99.7 % |
| 1000 | 99.8 % |

Median rank of the correct image: **4**.

![Recall gained per widening](metrics/recall-ceiling-gains.png)

| Widening | Recall gained |
|---|---|
| 50 → 100 | **+6.6 pp** |
| 100 → 200 | +2.7 pp |
| 200 → 500 | +0.9 pp |
| 500 → 1000 | +0.2 pp |

**What this means.** At a 200-candidate pool, 98.7 % of correct answers are
*inside* the candidate set while Recall@1 is 30.6 % — roughly **68 points of
headroom** for a reranker, against 58.6 at the current pool. Past 200 the curve
is flat and widening only costs latency.

### Why this measurement is unusually trustworthy

It was taken **twice, independently**:

| | Local | Colab |
|---|---|---|
| Hardware | CPU | Tesla T4 |
| Search | ChromaDB HNSW (approximate) | brute-force 5000×5000 matmul (exact) |
| Recall@50 | 89.0 % | 89.4 % |
| Recall@100 | 95.6 % | 96.0 % |

Two different algorithms on two different machines agree to within **0.4 pp**,
with exact search uniformly and slightly *higher* — precisely the direction and
magnitude an approximate index should lose by. That agreement is stronger
evidence than either number alone.

The Colab run was then repeated a third time, from a different session on a
different VM, and produced **bit-for-bit identical output**: all 5 000 per-query
ranks equal, and identical PNG bytes. The notebook is deterministic.

Artifacts: [`metrics/runs/caption-exact-ceiling.json`](metrics/runs/caption-exact-ceiling.json)
(includes all 5 000 per-query ranks and full environment provenance),
[`metrics/runs/caption-pool100.json`](metrics/runs/caption-pool100.json),
[`../notebooks/04_colab_recall_ceiling.ipynb`](../notebooks/04_colab_recall_ceiling.ipynb).

---

## 10. Speed

Measured live from `/api/metrics`, not estimated:

| Stage | p50 |
|---|---|
| Stage 1 retrieval | 92.2 ms |
| Stage 2 re-scoring | 0.3 ms |
| Stage 3 heatmap (on demand, one image) | ~300 ms |

**Containerisation costs nothing measurable.** 40 paired samples, each query sent
to both host and container back to back with the order shuffled: paired delta
**−2.8 ms, 95 % CI [−14.2, +8.6]** — an interval spanning zero. Raw p50s were
71.1 ms host vs 78.5 ms container, but the run was not on an idle machine, so the
*paired delta* is the result and the p50s are context.
[`metrics/container-vs-host-latency.md`](metrics/container-vs-host-latency.md).

**Rate limiting is real and was proven by breaking it.** A deliberate 30-request
burst produced **21 × 200 and 9 × 429**. A benchmark that merely paces itself
under the limit can never demonstrate that the limiter works.

---

## 11. The API

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | liveness |
| `/api/search/text` | POST | text query |
| `/api/search/image` | POST | uploaded image query (multipart) |
| `/api/search/image_url` | POST | image-URL query |
| `/api/similar/{image_id}` | GET | more like this |
| `/api/images/{image_id}/heatmap` | GET | saliency overlay for one image. Takes `query` for text and an optional `query_ref` from an image search; the response names the `method` and `model` that drew it and whether it localised |
| `/api/stats` | GET | what is actually loaded, plus the measured score anchors and heatmap localisation |
| `/api/metrics` | GET | latency percentiles + sample counts |

`top_k` and `pool` are both caller-controlled. `pool` is how many candidates
stage 1 retrieves, defaulting to `RETRIEVAL_TOP_K = 50` and capped at
`MAX_POOL = 200`; `top_k` cannot exceed *this request's* pool and is refused with
a 422 rather than silently under-filled. The default pool is deliberately
unchanged, because every accuracy figure in this document was measured at 50.

Widening is offered because the pool bounds everything downstream — stage 2 can
only reorder what stage 1 fetched. Measured live, `pool=200` costs about 3 ms of
extra retrieval time. Past 200 the ceiling curve is flat (§9), which is why that
is the cap.

Both limits have now been got wrong once each, in the same way and in different
places: a bound written out as a literal beside a bound read from settings, and
an inner helper re-clamping a value its caller had already resolved. Each returned
**200 with fewer results than were asked for**. A parameter the schema accepts and
the behaviour quietly ignores is this project's most repeated defect.

`/api/metrics` returns the **sample count** alongside every percentile, because a
p95 computed over three samples is not a p95.

In the container, FastAPI serves the API, the media files *and* the built React
bundle from a single origin — one process, one port, **no CORS surface**.

---

## 12. Testing

| Suite | Count | Notes |
|---|---|---|
| pytest (fast) | 262 | no model downloads |
| pytest (slow) | 25 | model-backed, excluded from CI |
| vitest | 106 | frontend |

Plus `ruff check` and `ruff format --check` across the repo (`reports/` is
excluded from formatting, because a repo-wide formatter reformats Python fenced
inside Markdown and would silently edit submitted documents).

`scripts/smoke_deploy.py <url>` is the gate for claiming a deployment works. It
runs over real HTTP from outside and checks index size, that the SPA does not
shadow `/api`, that every image URL resolves to real bytes, that `top_k` is
honoured and its ceiling refused, that the rate limiter refuses a flood, and that
two different queries produce two byte-different heatmaps.

**Two of those checks have been caught being unable to fail, and both are fixed.**
The heatmap byte-diff passed throughout the misregistration months. The rate-limit
probe sent 25 *sequential* requests to an endpoint costing about two seconds each,
against a bucket refilling at 30/min — a sequential client cannot outrun that, so
the probe reported the same reassuring note whether the limiter worked, was
misconfigured, or was off. It is now 40 concurrent requests against a burst of 10,
and a flood that draws no 429 is a failure rather than a note. **A check that has
never been observed to fail has not been shown to work; make each one fail on
purpose once.**

---

## 13. What this system does not do

Stated plainly, because a reviewer will find these anyway and it is better to
have named them first.

| Limitation | Detail |
|---|---|
| **No training or fine-tuning** | CLIP is used zero-shot. There is no training loop anywhere in the repository. |
| **5 000 images** | COCO val2017. The 118 k train split is indexable but breaks the bake-the-index-into-the-container deployment plan. |
| **The corpus is closed-domain** | Measured: the 80 COCO categories occupy a median **1.56 %** of the images each, every other word in the corpus's own captions a median **0.04 %** — a 39× gap — and **83 % of that vocabulary describes fewer than 10 of the 5 000 images**. Ask for something outside the 80 and the ranking degrades to nearest-neighbour, with no threshold that could say "nothing matches" because the score distributions overlap. This is a property of COCO at any size: train2017 is 24× larger and contains **2** images mentioning welding. [corpus-scope.md](metrics/corpus-scope.md). |
| **Stage 2 is inert** | It reorders essentially nothing at this scale. See [§5](#5-stage-2--re-scoring-and-why-it-is-not-a-reranker). |
| **Two-term queries are weak** | P@10 15.1 %. A real limitation, measured rather than hidden. |
| **`data/` is not in the repository** | 119 MB (34 MB index, 79 MB thumbnails, 11 MB annotations; 94 MB before the DINOv2 collection was added). A fresh clone starts cleanly and every search returns nothing. `RUN_ME.bat` detects this and refuses to start with instructions, so it fails honestly — but a reviewer cloning the repo cannot see it work without obtaining the index separately. **This is the biggest remaining gap.** |
| **No live deployment** | The Hugging Face Space does not exist. The Dockerfile, the checklist and the smoke test are all written and the container has been built and verified locally. |
| **CI is younger than the code** | Moving the submission to GitLab silently disabled the GitHub Actions workflow, which stayed in the tree looking alive; `.gitlab-ci.yml` now runs the same lint, fast-pytest and frontend jobs on push. Everything committed before it was gated only by local runs. |
| **`data/images` is empty by design** | It held a byte-identical duplicate of the thumbnails. The API degrades both URLs to whichever file exists. Not damage. |

---

## 14. Anticipated questions

**Q1. Recall@1 is only 30 %. Isn't that bad?**

It is almost exactly the published zero-shot CLIP ViT-B/32 result for COCO 5k
text-to-image retrieval, and matching it is the *point*. A pipeline with a subtle
bug — wrong normalisation, mismatched preprocessing, a drifted checkpoint — lands
far below its baseline, not a point away from it. Landing on the baseline is the
evidence that indexing and querying are correct.

Also, R@1 understates the experience: R@10 is 65.9 % and the median rank of the
correct image is **4**. A user looking at a grid of results is served by R@10,
not R@1.

**Q2. You call it "multi-stage". Does stage 2 actually do anything?**

No, and that is a measured finding rather than an admission. It reordered the top
10 for 1 of 5 000 caption queries and 0 of 318 phrase queries, and moved no
metric. It re-scores ANN output with exact cosine in the *same* embedding space,
so the only thing it can fix is a near-tie the index got wrong — and at 5 000
vectors HNSW is nearly exact. It is kept because it costs 0.3 ms, because it
becomes load-bearing as the index grows, and because it is the seam a real
reranker plugs into. It is described as a **correctness pass**, never as a
reranker.

**Q3. Then why is there a ViT-L/14 reranker in the config?**

The code path exists and is tested; the model is deliberately **not loaded**.
Loading a 600 MB model whose 768-D embedding space has nothing to compare against
is just occupied RAM. It activates automatically when a ChromaDB collection named
`images_vitl14` exists. The notebook that builds it is written
([`../notebooks/03_colab_index_vitl14.ipynb`](../notebooks/03_colab_index_vitl14.ipynb))
and has not been run.

Its acceptance rule was **pre-registered in commit `ab4c677`, before any number
existed**: adopt only if the paired confidence interval on phrase-set P@10 lies
entirely above zero and no secondary interval lies entirely below. Any other
outcome is a negative result, written up as such. No iterating until a number
moves.

**Q4. How do I know the heatmap isn't just a pretty picture?**

Because that is exactly what it was once, and it survived for months. The
permanent guard requests a heatmap for the same image under two different queries
and asserts the bytes differ; a query-independent implementation fails it
immediately, over real HTTP. See [§6](#6-stage-3--explainability).

**Q5. Why read the saliency at 75 % depth and not the final layer?**

Because at the final block the map is *empty*, and provably so. CLIP keeps only
the CLS token at the end, so patch tokens in the last block feed nothing
downstream — their gradient is exactly zero. Early blocks are noise. 75 % depth
reaches CLS through later layers while patch tokens still carry gradient.

**Q5b. How do you know the heatmap points at the right thing, not just at
something different for each query?**

Because it is scored. A pointing game over 1200 COCO objects checks whether the
hottest patch, mapped back through the crop, lands inside a ground-truth box of
the queried category, against the chance of a random point doing so: 17.5 % vs
1.5 % on small objects, 59.0 % vs 10.8 % on medium, 80.5 % vs 50.4 % on large.
The sample, the strata and the acceptance rule were fixed in
`reports/metrics/HEATMAP_PROTOCOL.md` before the harness existed, and the
threshold for suppressing weak maps was tuned on a held-out half that the
reported figures never came from. Full result:
`reports/metrics/heatmap-localisation.md`.

**Q6. Why do two-word queries perform so badly?**

CLIP's text encoder behaves substantially like a bag of words. It represents
"dog" well and "couch" well, but not reliably "dog *and* couch" as a joint
constraint. This is a known property of contrastive image-text models. The
project measures it (15.1 % P@10 over 240 such queries) rather than avoiding it,
and it is the single largest improvement opportunity. The interface now makes it
visible too: any compound query offers a breakdown that searches each term
separately and outlines the images returned for more than one, so a thin overlap
row shows the failure directly.

**Q7. Why don't you report recall on the phrase benchmark?**

Because it would be meaningless. Relevance there is set-valued and the median
category covers 127 of 5 000 images, capping Recall@10 at 7.9 % for a perfect
ranker. Reporting 5 % recall would read as failure while measuring only the size
of the relevant set. Precision@K and hit@1 are the appropriate metrics, reported
per stratum.

**Q8. Why 50 candidates? Is that a guess?**

It was, and now it isn't. Recall@50 = 89.4 %; Recall@200 = 98.7 %. Widening
50 → 100 recovers 6.6 points of ceiling for a few milliseconds; past 200 the curve
is flat. See [§9](#9-the-candidate-pool-ceiling). The number 50 is currently a
defensible default, and the measurement to change it now exists.

**Q9. Does the API tell the truth about itself?**

Now, yes — and this was a real bug. `/api/stats` used to echo the *configured*
`CLIP_RERANK_MODEL` and answer `"ViT-L/14"` on a process running with no reranker
at all: the deployed API asserting exactly the capability this project's own
report disavows. It now returns the **loaded** model or `null`, with
`rerank_mode` alongside, read from `CrossEncoderReranker.mode`.

**A config value is a plan; a loaded model is a fact.** The API reports facts.

**Q10. Can uploaded images pollute the benchmark?**

No, and this was also once a real bug. An earlier version added every uploaded
image to ChromaDB, meaning any search could silently grow the corpus and
invalidate every accuracy number measured from it. **Uploads are queries, never
corpus.**

**Q11. Is the evaluation measuring the actual product, or a copy of it?**

The evaluator queries ChromaDB directly for speed, so this is a genuine risk. It
is closed by a parity check: 50 queries are also driven through the real
`SearchEngine` and the top 10 must match. They match 50/50.

**Q12. Is any of this reproducible?**

The ceiling measurement was run three times — once on CPU with an approximate
index, twice on Colab GPUs with exact search — and the two Colab runs, on
different VMs in different sessions, produced **bit-for-bit identical** output:
5 000 identical per-query ranks and identical figure bytes. Every run JSON records
the seed, the query count, the index size, a SHA-256 of the sorted index ids, the
model, the device, and the library versions.

**Q13. What would you do next, and why that?**

In order:

1. **Widen the candidate pool to 100–200.** Measured, cheap, +6.6 pp of ceiling.
2. **Attack two-term queries.** The largest real weakness, 71 points below
   single-noun performance.
3. **Build the ViT-L/14 collection** and apply the pre-registered rule — accepting
   a negative result if that is what it is.

Note that (1) makes (3) more valuable, by giving any reranker more room to work.

---

## 15. Reproducing every number

All commands from the repository root, with the virtual environment active.

```bash
# Caption benchmark, 5 000 queries (~3.5 min, CPU)
python scripts/evaluate_retrieval.py --n 0 --seed 42

# Widen the candidate pool; recall@K now follows --pool
python scripts/evaluate_retrieval.py --n 0 --pool 200

# Phrase benchmark, per stratum
python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json

# Parity: evaluator vs the real SearchEngine
python scripts/evaluate_retrieval.py --parity 50

# Image-to-image, with its random control, in both spaces
python scripts/evaluate_image_search.py                    # CLIP arm
python scripts/evaluate_image_search.py --space dinov2     # the arm that ships

# Saliency localisation, text path: arm 2 is what ships
python scripts/evaluate_heatmap.py --arm 2

# Saliency localisation, image path, and the registered rules
python scripts/evaluate_dino_saliency.py --arm a           # what it replaced
python scripts/evaluate_dino_saliency.py --arm b           # what ships
python scripts/evaluate_dino_saliency.py --arm c           # measured and rejected
python scripts/evaluate_dino_saliency.py --compare         # arm A vs B
python scripts/evaluate_dino_saliency.py --compare-bc      # arm B vs C

# What the corpus can be asked
python scripts/measure_corpus_scope.py

# Container vs host latency, paired and shuffled
python scripts/measure_container_latency.py

# Deployment gate, over real HTTP
python scripts/smoke_deploy.py http://localhost:8000

# Tests
pytest -m "not slow"        # 262
pytest -m slow              # 25, downloads models
cd frontend && npx vitest --run    # 106
ruff check . && ruff format --check .
```

**A re-run must leave `git diff` empty.** The evaluators rewrite their committed
artifacts under `metrics/runs/`, so any change that moves a published number shows
up as a diff rather than as an argument. Observed to fail once, on 1 of 500
queries of the image-search evaluator, cause not established — recorded in
`metrics/dino-saliency.md` rather than left as an absolute claim.

The exact ceiling curve is
[`../notebooks/04_colab_recall_ceiling.ipynb`](../notebooks/04_colab_recall_ceiling.ipynb)
— upload to Colab, select a T4 runtime, Run all. It downloads its own COCO data
and needs nothing from the laptop. About four minutes.

Every measurement in `reports/metrics/` records the command that produced it, the
seed, the index id-hash and the wall-clock time.

---

## 16. File map

```
backend/
  app.py                     app wiring: middleware, media mounts, routers, SPA mount
  routes/search.py           text, upload, image-URL, find-similar
  routes/images.py           heatmap
  routes/system.py           health, stats, metrics
  api_schemas.py             request/response models; top_k and pool bounds
  engine_state.py            the single engine instance the routes read
  search_engine.py           the three stages
  search_types.py            result dataclasses; UnknownImage, ImageSpaceUnavailable
  image_index.py             every ChromaDB call; the DINOv2 completeness guard
  heatmap_service.py         picks which model explains a result; cache key, eviction
  query_refs.py              keeps a query image alive from search to explanation
  heatmap_quality.py         loads the published localisation figures for /api/stats
  score_scale.py             loads the measured score anchors
  metrics.py                 rolling latency buckets
  image_intake.py            upload decode, size limits, SSRF guard
  config.py                  pydantic-settings, reads .env
  ratelimit.py               per-IP token bucket
  pipeline.py                local indexer
  models/
    clip_encoder.py          CLIP wrapper; attention capture; saliency
    dino_encoder.py          DINOv2 wrapper; the image-query space and its saliency
    cross_encoder.py         stage 2; picks exact-cosine or vit-l14 at startup
    attention_viz.py         Geometry per model, crop box, display scaling, overlay

frontend/src/
  App.jsx                    layout; composes the pieces below
  hooks/useImageSearch.js    search-mode state machine
  constants.js               result counts, pool sizes, examples, mode labels
  components/                SearchBar, ResultsGrid, ImageCard, ImagePreviewModal,
                             PipelineStats, QueryBreakdown, ModeChip, ErrorCard,
                             EmptyState, ScoreNote, SkeletonGrid, HeatmapNote
  services/api.js            Axios client
  lib/search.js              query helpers (unit-tested)

scripts/
  evaluate_retrieval.py      caption + phrase benchmarks, parity mode
  evaluate_image_search.py   image-to-image with random control, either space
  evaluate_heatmap.py        pointing game, text path
  evaluate_dino_saliency.py  pointing game, image path; arms A, B and rejected C
  measure_corpus_scope.py    what share of the corpus each subject occupies
  measure_score_anchors.py   the score bands /api/stats reports
  generate_heatmap_examples.py
  diagnose_heatmap_category.py
  capture_screenshots.py     the README images, from a running instance
  build_query_set.py         builds the 318-query phrase set
  compare_runs.py            paired comparison between two run JSONs
  smoke_deploy.py            deployment gate over real HTTP
  measure_container_latency.py
  index_images.py            local indexing entry point
  import_vitl14.py           imports the ViT-L/14 .npz into ChromaDB
  run_me.ps1                 launcher behind RUN_ME.bat

notebooks/
  01_colab_index_coco.ipynb      builds the shipped ViT-B/32 index
  02_evaluate_pipeline.ipynb     early evaluation (superseded by scripts/)
  03_colab_index_vitl14.ipynb    builds the 768-D space — written, never run
  04_colab_recall_ceiling.ipynb  exact recall@K ceiling curve

reports/
  TECHNICAL_REFERENCE.md         this document
  SUPERVISOR_REPORT_STAGE1.md    staged submission
  SUPERVISOR_REPORT_STAGE2.md    staged submission
  metrics/PART1_PROTOCOL.md      pre-registered protocol, retrieval
  metrics/HEATMAP_PROTOCOL.md    pre-registered protocol, text saliency
  metrics/DINOV2_PROTOCOL.md     pre-registered protocol, the image space
  metrics/DINO_SALIENCY_PROTOCOL.md  pre-registered protocol, image saliency
  metrics/*.md                   one file per measurement
  metrics/runs/*.json|.log       raw per-query results + console logs

tests/                       262 fast + 25 slow pytest
eval/phrase_queries_v1.json  the 318-query phrase benchmark
data/                        NOT in the repository — see §13
```
