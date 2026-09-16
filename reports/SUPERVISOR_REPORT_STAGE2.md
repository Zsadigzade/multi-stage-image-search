# Stage 2: Measurement, Explainability and Deployment
## Supervisor Progress Report

**Project:** Multi-Stage Image Search System (CLIP + re-scoring + visual explanations)
**Period covered:** Stage 1 completion through measured evaluation and deployment packaging
**Report date:** 2026-08-26
**Status:** measured, packaged, not yet publicly deployed

> Every number in this report traces to a command that was run and whose output is
> stored under `reports/`. Numbers pending during drafting were carried as literal
> markers, each with a pre-written fallback sentence, so that a missing measurement
> could never be filled with a plausible estimate. **All are now closed** — four
> filled with a measurement, one resolved to its fallback because the measurement
> was not made. Section 9 states which is which.

---

> ### Since this report was written — added 2026-09-06, body unchanged
>
> This is a progress report for a period ending **2026-08-26** and its figures are
> left exactly as they were measured then. Four things below have since been
> superseded. Nothing in the body has been edited; this note exists so a figure
> here is not mistaken for the current one.
>
> | Stated here | Now |
> |---|---|
> | Image queries ranked by CLIP, P@10 **72.2 %** | **DINOv2 ViT-B/14**, P@10 **80.9 %**, +8.7 pp CI [+6.6, +10.8] — `metrics/dinov2-image-search.md` |
> | One saliency mechanism, CLIP | **Three**, chosen by query type; an image query is explained by the model that ranked it, +27.5 pp over what it replaced — `metrics/dino-saliency.md` |
> | 42 vitest, 213 pytest | 109 vitest, 329 pytest |
> | Candidate pool fixed at 50 | A request parameter, default 50, capped at 200 |
>
> Also measured since, and not covered here at all: **the corpus is closed-domain** —
> `metrics/corpus-scope.md`. [`TECHNICAL_REFERENCE.md`](TECHNICAL_REFERENCE.md) is the
> living document and is current.

---

> ### Second addendum — added 2026-09-12, body still unchanged
>
> Two claims in the body have since become false rather than merely superseded.
> They are corrected here and left standing there, so the record of what was
> believed on 2026-08-26 survives intact.
>
> **1. §3.1 and §9 say the ViT-L/14 collection was never built and the
> pre-registered rule therefore took its fallback. Both were true when written and
> neither is true now.** The collection was built on this laptop's CPU on
> 2026-09-07 — 5 000 vectors, about 2 h 20 min at 1.55 s/image — and the arm was
> measured against the rule quoted verbatim in §3.1, which was **not** renegotiated.
>
> | Endpoint | baseline | + ViT-L/14 | paired delta | 95 % CI |
> |---|---|---|---|---|
> | **P@10, single + pair** (primary) | 29.90 % | **31.49 %** | **+1.58 pp** | **[+0.43, +2.77]** |
> | caption R@1 | 30.4 % | **35.3 %** | +4.88 pp | [+3.64, +6.16] |
> | caption R@10 | 65.9 % | **70.5 %** | +4.58 pp | [+3.44, +5.72] |
> | caption R@50 | 89.1 % | 89.0 % | −0.10 pp | [−0.22, +0.02] |
>
> The primary CI lies entirely above zero and no secondary CI lies below it, so
> **the rule adopts it.** R@50 not moving is the check that a reranker only
> reorders its own pool. **The pair stratum on its own does not move** (CI spans
> zero): a larger encoder of the same shape does not fix composition.
>
> **Where it is switched on is a separate decision from whether the rule adopted
> it, and the two came out differently.** It costs +1.9 GB resident, a 4.8 GB peak
> while loading, and **+155 ms of ViT-L/14 text encoding on every query** against
> ViT-B/32's 59.9 ms. So:
>
> | Where | `LOAD_RERANK_MODEL` | Stage 2 is |
> |---|---|---|
> | Docker image (`Dockerfile`) | `True` | a real reranker — ViT-L/14, reorders 5000/5000 caption and 318/318 phrase queries |
> | Laptop default (`backend/.env`, `RUN_ME.bat`) | `False` | a correctness pass — exact cosine in the same ViT-B/32 space, 1 reorder in 5 000 |
>
> **So every sentence in this report calling stage 2 a correctness pass is still
> true of the configuration it was measured in, and false of the container.**
> `/api/stats` reports the loaded model, never the configured one, so the running
> system always says which of the two it is. `metrics/vitl14-rerank.md`.
>
> **2. §9 says image-to-image retrieval "has never been measured against a
> protocol".** It has: `metrics/DINOV2_PROTOCOL.md` and
> `metrics/dinov2-image-search.md`, registered in `2bb7485` before the first
> DINOv2 vector existed.
>
> Also since, and not covered here at all: **eleven defects have been found in the
> heatmap *renderer*, none in the saliency map** — `metrics/overlay-rendering.md`.
> Every transform involved is monotone, so **no localisation figure in this report
> moved.**

---

> ### Third addendum — added 2026-09-15, body still unchanged
>
> **1. The header's "not yet publicly deployed", and §5's Hugging Face plan, are
> superseded.** Free Hugging Face Docker Spaces now require a paid plan (the API
> answers 402), so the plan in this report cannot be carried out as written. The
> permanent demo is instead **https://zsadigzade.github.io/image-search-demo/**, a
> static build of the same interface that runs CLIP and DINOv2 in the visitor's
> browser. Each part was measured against this backend under a rule committed before
> the measurement: text search matches its top result on 318/318 phrases; the text
> heatmap is the same method computed from a precomputed per-image basis, its overlay
> within 0.1 grey levels of the backend's; image search matches the top result on
> 98.5 % of 200 queries after a first run failed its rule on image resizing.
> `metrics/BROWSER_TEXT_ENCODER_PROTOCOL.md`, `metrics/BROWSER_IMAGE_ENCODER_PROTOCOL.md`.
>
> **2. The container's result bars were wrong with ViT-L/14 loaded.** Its scores were
> scaled by the ViT-B/32 band and every bar read zero; the second addendum's container
> row was never run in a built image until 2026-09-15. ViT-L/14 now has its own measured
> band (`metrics/runs/score-anchors.json`). No figure in this report depended on the bars.
>
> Also since, and not covered here at all: the renderer's speckle rule (2026-09-07) was
> measured with eight-connected components, not the four-connected ones its registration
> names — an OpenCV argument slip shared by the measurement and the renderer, so the two
> agree and only the word was wrong. `metrics/speckle-preregistration.md` addendum.

---

## Executive summary

Stage 1 built a system and asserted it worked. Stage 2 measured it, and the
measuring changed several of the claims.

**What was confirmed.** Retrieval accuracy over all 5 000 COCO val2017 images is
R@1 30.4 %, R@5 55.0 %, R@10 65.9 %, MRR 0.4210 — reproduced exactly this stage,
inside a 0.1 pp drift gate. That lands on the published zero-shot CLIP ViT-B/32
COCO 5k baseline, which is the evidence that the pipeline is wired correctly end
to end. The explainability feature is genuinely query-conditional, proved by
byte-diffing two queries against one image rather than by looking at an overlay.
The container builds, boots, and passes an external HTTP smoke test against the
real index.

**What was measured for the first time.** Two numbers that did not exist before
this stage and that change what should happen next. **R@50 = 89.0 %** is the
candidate-pool ceiling: the correct image is retrievable for 89 % of queries but
ranked first for 30.4 %, so there is 58.6 pp of headroom a stronger second stage
could win, and 11 % that no reranker can reach without widening the pool. And on
the short phrases users actually type — a workload never previously measured —
**hit@1 is 40.6 %**, which decomposes into 90.5 % for single-category phrases
and 25.4 % for two-category phrases. Compositional queries are where this system
is weak, and now that is a number rather than an impression.

**What was corrected.** Stage 1 described a three-stage pipeline whose second
stage improved results. It does not. Stage 2 is exact re-scoring in the same
embedding space as stage 1, and it is measurably inert: across 8 queries and 40
results in the deployment capture, every result's re-scored value equalled its
retrieval value to four decimal places. Stage 1 also reported a 167 ms search
latency that later measurement did not reproduce, and described a heatmap
implementation that was, at the time, returning image luminance and ignoring the
query entirely.

**What is still open.** Whether a genuinely stronger second stage — ViT-L/14
cross-encoding — improves on the baseline is the one open question worth
answering, and its outcome was pre-registered before the number existed. No
public deployment exists.

---

## 1. Architecture

```
                    ┌──────────────────────────────────────┐
   text query  ───► │  STAGE 1  retrieval                  │
   or image         │  CLIP ViT-B/32, 512-D                │
                    │  encode query, cosine ANN in Chroma  │
                    │  returns RETRIEVAL_TOP_K = 50        │
                    └──────────────────┬───────────────────┘
                                       │ 50 candidates
                    ┌──────────────────▼───────────────────┐
                    │  STAGE 2  re-scoring                 │
                    │  exact cosine in the SAME space      │
                    │  (ViT-L/14 mode: inactive, §3)       │
                    │  sorts, truncates to top_k           │
                    └──────────────────┬───────────────────┘
                                       │ top_k results (default 24, max 50)
                    ┌──────────────────▼───────────────────┐
                    │  RESPONSE                            │
                    │  ids, scores, thumbnail URLs,        │
                    │  retrieval_ms / rerank_ms / total    │
                    └──────────────────┬───────────────────┘
                                       │ user clicks one result
                    ┌──────────────────▼───────────────────┐
                    │  STAGE 3  explanation, on demand     │
                    │  Grad-CAM at 75 % of ViT depth,      │
                    │  conditioned on the text query       │
                    │  7×7 patch grid → upscaled overlay   │
                    └──────────────────────────────────────┘

   index: ChromaDB, one collection `images`, 5 000 ViT-B/32 embeddings
   images: 5 000 JPEG thumbnails at 256 px — the only image files that exist
   serving: one uvicorn process serves API, /media and the React bundle
```

Stage 3 is deliberately not in the search path. It costs roughly two orders of
magnitude more than a search and is only wanted for one image at a time, so it
runs when the user asks for it and its results are cached on disk.

---

## 2. Method — how retrieval accuracy is measured, and why it is the evidence

`scripts/evaluate_retrieval.py` encodes COCO val2017 captions as queries and
asks whether the image that caption describes comes back. Recall@K is the
fraction of queries whose correct image appears in the top K; MRR is the mean of
1/rank. The run covers all 5 000 images on CPU in about three and a half
minutes. Only captions are encoded — the image embeddings are already indexed —
which is why no GPU and no Colab session is needed.

**Why matching a published baseline is the result, rather than a disappointing
one.** A reasonable reader asks why 30.4 % R@1 counts as success. The answer is
that this system does not train anything. It composes a pre-trained CLIP
ViT-B/32 with a vector index, and the published zero-shot number for exactly
that model on exactly this 5 000-image benchmark is what it should reproduce if
every step is correct. The failure mode of a subtly broken pipeline — a
normalisation dropped, embeddings written in the wrong order, the wrong distance
metric, text and image encoders mismatched — is not a score slightly below
baseline. It is a score far below it, often near chance. Landing on the
published figure is therefore a strong end-to-end correctness check on encoding,
indexing, retrieval and scoring at once, which is precisely what an integration
project needs to demonstrate.

### 2.1 Measured retrieval accuracy

Caption queries, all 5 000 images, measured 2026-08-16:

| Metric | Stage 1 | + Stage 2 |
|---|---|---|
| R@1 | 30.4 % | 30.4 % |
| R@5 | 55.0 % | 55.0 % |
| R@10 | 65.9 % | 65.9 % |
| R@50 | 89.0 % | 89.0 % |
| MRR | 0.4210 | 0.4210 |

Re-run for this stage and **reproduced exactly**, inside the 0.1 pp drift gate.
Nothing about the index, the weights or the encoder has moved, so every
comparison built on this baseline is valid
(`reports/metrics/baseline-caption-eval.md`).

### R@50 = 89.0 % — the number that governs the reranker question

This is the first measurement of the **candidate-pool ceiling**, and it is the
most decision-relevant number produced this stage. Stage 1 retrieves 50
candidates; any second stage can only reorder them. Therefore:

- the correct image is somewhere in the pool for **89.0 %** of queries
- stage 1 puts it first for **30.4 %**
- the **58.6 pp gap** is what a perfect reranker over this pool could win
- the remaining **11.0 %** is unreachable without widening the pool

There is real headroom, so the ViT-L/14 experiment is worth its GPU time. Had
R@1 sat close to R@50 the question would have been answered here for free, at no
cost — which is exactly why the ceiling is worth measuring before building the
thing that targets it.

### 2.2 Short-phrase queries — a benchmark that did not exist

The evaluator above scores full sentences, because COCO captions are full
sentences. The product's users type short phrases. Nobody had ever measured
phrase-to-image retrieval, which meant no proposed improvement could be shown to
help the queries a demo actually uses.

A 318-query short-phrase set was built for this stage, seeded, committed, and
regenerable from `scripts/build_query_set.py`. Relevance comes from COCO
instance annotations: an image is relevant when its annotations contain the
queried category.

**Recall@K is deliberately not reported on this set, and the reason is worth a
paragraph.** Relevance here is set-valued rather than a single correct image.
The median category covers 127 of the 5 000 indexed images; `person` covers
2 693. Recall@10 for a median query therefore has a ceiling of 10/127 = **7.9 %
even for a flawless ranker**. Reporting it would produce a number that reads as
catastrophic failure while describing perfect behaviour. Precision@K and hit@1
are reported instead.

| Metric | Stage 1 | + Stage 2 |
|---|---|---|
| P@5 | 33.8 % | 33.8 % |
| P@10 | 31.5 % | 31.5 % |
| hit@1 | 40.6 % | 40.6 % |

**hit@1 of 40.6 % is the headline for the queries the product actually
receives** — a relevant image first, four times in ten, from a 5 000-image
corpus with no training.

Results are reported per stratum and never pooled, because with relevant-set
sizes spanning 8 to 2 693 a pooled mean tracks query difficulty rather than
ranking quality:

```
stratum       n  mean |R|       p@5      p@10     hit@1
-------------------------------------------------------
head         15       483     68.0%     63.3%     73.3%
pair        240        18     17.2%     15.1%     25.4%
single       63       117     88.9%     86.3%     90.5%
```

The stratification is the finding. Single-category phrases ("a dog") are handled
very well — hit@1 90.5 %. Two-category phrases ("dog on a couch") drop sharply
to hit@1 25.4 %, which is where compositional understanding is genuinely weak
and where a stronger second stage would have to earn its cost. That distinction
was invisible in the caption-set numbers.

The two sets are not comparable to each other; each is a baseline for its own
set. Full method, seed and verbatim output in
`reports/metrics/baseline-phrase-eval.md`.

### 2.3 Prompt templating

CLIP is known to respond to prompt engineering — `"a photo of {}"` rather than a
bare noun phrase. No template existed anywhere in this repository. One was added
behind a configuration flag, defaulting **off** until measured, and evaluated on
both sets interleaved and shuffled.

Result: **no improvement on the primary endpoint, and a regression on the
stratum the demo leans on hardest.** Against `off`, the single template moved
single-noun P@5 by **−3.17 pp** (95 % CI [−6.35, −0.32]) and P@10 by **−2.06 pp**
([−4.13, −0.16]) — both intervals clear of zero. The 7-template ensemble moved
nothing detectable anywhere: every confidence interval on both benchmarks spans
zero. On the caption set neither template changed R@1, R@10 or MRR detectably.

The pre-registered rule was to flip the default only if phrase-set P@10 improved
*and* the caption set did not regress. Phrase P@10 improved under neither
condition, so **`PROMPT_TEMPLATE_MODE` ships `off`** — no iteration, no third
template family, and no enabling because a hit@1 figure looked encouraging.

Read as two means rather than as paired differences, three of these arms would
have been narratable as findings; none survives its confidence interval. Cost, had
it been enabled: `single` is free, the ensemble costs 7 text encodes per query —
379 ms against 48 ms batched, on top of a 6.7 ms retrieval step. Full tables in
`reports/metrics/prompt-template.md`.

Interleaving is not a detail. An earlier benchmark in this project measured a
tidy "+18.7 ms" effect condition-by-condition that turned out to be entirely
machine drift; interleaved and shuffled, the same effect was +0.5 ms.

---

## 3. Stage 2, honestly

Stage 1's report described a three-stage pipeline in which stage 2 "ensures
top-10 results are exactly sorted by similarity". That description is accurate
and its implication is not. Stage 2 re-computes cosine similarity between the
query and the 50 retrieved candidates **in the same embedding space stage 1 used
to retrieve them**. It corrects for approximation in the ANN index. It cannot
change a ranking that the index got right, and the index gets it right almost
always.

Three independent measurements now agree:

1. On the caption set it changed the top 10 for **1 query in 5 000** and moved no
   metric — every stage-1 and stage-2 column is identical, including MRR to four
   decimal places.
2. On the phrase set, P@5, P@10 and hit@1 are identical with and without it, in
   every stratum.
3. In the deployment capture, all 40 returned results across 8 queries had
   `retrieval_score == rerank_score` to four decimals.

**It is therefore described in this report as a correctness pass, never as a
reranker.** The project has a standing rule against the latter word, because the
word was used for months on the strength of the architecture diagram rather than
a measurement.

### 3.1 The real reranker question, pre-registered

A genuine second stage needs a *different, stronger* model — ViT-L/14
cross-encoding, which sees query and image together rather than comparing two
independently-computed vectors. That requires a second embedding collection.

The outcome was written down before the number existed:

> If ViT-L/14 reranking does not beat R@1 30.4 % / R@10 65.9 %, it is written up
> as a negative result. The collection stays buildable, the reranker stays off,
> and stage 2 keeps being described as a correctness pass. Do not iterate until a
> number moves; do not enable it because it is close.

Outcome: **not measured this stage.** The ViT-L/14 collection was not built —
it needs a Colab GPU session that has not been run — so there is no number to
judge against the rule above. Stage 2 remains a correctness pass and the question
remains open. `reports/metrics/vitl14-rerank.md` carries the status in place of a
result, and says in its first line that nothing in it should be read as evidence
either way.

> 🔴 **No longer true — measured 2026-09-07, on CPU rather than a GPU session.**
> The rule above was judged unchanged and **adopts** the arm: primary P@10
> +1.58 pp, CI [+0.43, +2.77]. It is enabled in the container and off on the
> laptop, for a reason that is about cost and not about the rule. See the second
> addendum at the top of this report and `reports/metrics/vitl14-rerank.md`.

What *is* settled without the GPU session: stage 2 is inert today (1 reorder in
5 000 caption queries, 0 in 318 phrase queries, 0 across the deployed capture's 40
results), and the pool ceiling says the experiment is worth running — the correct
image sits in the retrieved 50 for 89.0 % of queries but is ranked first for
30.4 %. The pipeline is built and unrun: `notebooks/03_colab_index_vitl14.ipynb`,
`scripts/import_vitl14.py`, `evaluate_retrieval.py --rerank vit-l14`. The decision
rule above is committed separately at `ab4c677`, so its git timestamp shows it
predates any number it will judge.

Pre-registration matters here for a specific reason. A reranker that is enabled
because its number is "nearly" better is a permanent 600 MB of RAM and a latency
cost bought with nothing, and it is very hard to remove later because the
architecture diagram will have been redrawn around it.

### 3.2 A defect this analysis surfaced

`/api/stats` reported `"rerank_model": "ViT-L/14"` even in the deployed
container, which runs with the rerank model switched off. The endpoint echoed a
configuration value without asking whether the model was loaded. The API
therefore advertised exactly the capability this report is at pains not to claim.
Raised in a handoff note to Part 2 (`reports/handoff/for-part-2-stats-rerank-model.md`, removed from the tree on 2026-09-01, last present at `9c8554c`).

**Fixed.** `SearchEngine.active_rerank_model_name()` returns a name only when a
rerank encoder was actually constructed against a matching collection, and `None`
otherwise; a companion `rerank_mode()` names what stage 2 is doing. Both read
`CrossEncoderReranker.mode`, which is decided from what was built rather than
from what was configured. The endpoint now answers:

```json
{"retrieval_model": "ViT-B/32", "rerank_model": null, "rerank_mode": "exact-cosine"}
```

verified over HTTP against the running server, and covered by two tests that
assert both states — because a field in the schema is not a field in the
behaviour until something asserts it, which is the same rule `top_k` was caught
by.

---

## 4. Explainability

When a user clicks a result, the system renders which regions of that image drove
its match to the query.

**Method.** Grad-CAM at 75 % of the vision transformer's depth, conditioned on
the text query, over ViT-B/32's 7×7 patch grid, upscaled and overlaid.

**Why 75 % and not the last block.** `VisionTransformer.forward` pools only the
CLS token. Final-block patch tokens have no downstream consumer, so their
gradient is exactly zero and a last-block Grad-CAM returns a blank map.
`GRADCAM_DEPTH = 0.75` selects a block deep enough to be semantic and shallow
enough to still influence the pooled output.

**Why the check is a byte-diff and not a look.** This feature previously returned
a plausible, attractive overlay for months while ignoring the query completely —
a forward hook was reading `None`, and the code fell through to a fallback that
rendered image luminance. Every panel looked convincing. The only check that
would have caught it is the one now used everywhere: render two *different*
queries against the *same* image and compare the bytes.

Verified 2026-08-25 against the deployed container:

```
### image_id=000000001584
  query A 'a red double decker bus': sha256=58a9b8fa451b72bc… len=22852
  query B 'the wheels of a bus':     sha256=e25d7cc4b00d248a… len=22124
  verdict: DIFFER (query-conditional)

### image_id=000000157365
  query A 'a man riding a skateboard': sha256=56943749933dfff5… len=11936
  query B 'the sky above the skater':  sha256=367d55136def6aea… len=12176
  verdict: DIFFER (query-conditional)
```

**Effect size varies, and the report says so.** In the committed evidence sheet
`media/heatmap_examples.png`, the bus and cat rows shift obviously between query
and contrast; the dog row barely moves. The maps are query-conditional — the
hashes differ every time — but "conditional" is not "dramatic on every image".
The overlays are also computed on 256 px thumbnails over a 7×7 grid, so they
localise a region, not an object boundary.

---

## 5. Deployment

**What exists.** A Docker image that packages the API, the built React bundle and
the 5 000-image index as one process on one port. The index (15 MB of ChromaDB
plus 80 MB of thumbnails) and the CLIP weights (338 MB) are baked in, so a cold
start reads local files instead of waiting on a CDN — which matters because a
free Hugging Face Space sleeps when idle, making cold start the common case.

**What was proved, on 2026-08-25**, by `scripts/smoke_deploy.py` over HTTP from
outside the process, exit code 0:

| Check | Result |
|---|---|
| Index size | 5 000 images |
| SPA served, not shadowing `/api` | pass |
| Text search, 3 queries at `top_k` 10/24/50 | pass |
| `top_k` default and ceiling | default 24; `top_k=51` rejected with 422 |
| Media URLs resolve | 6/6 |
| Heatmaps differ by query | `ab1ad9b5054c` vs `e805c294298a` |
| Rate limiter | 429 on a heatmap flood |

Full verbatim output and the image sha256 are in
`reports/deploy/smoke-2026-08-25.md`.

**What was not proved.** Anything about Hugging Face. No account exists, the
deploy workflow has never executed a line past its gate, and no Space has ever
been created. `reports/deploy/HF_SPACE_CHECKLIST.md` documents the steps and
reviews the workflow as the unverified code it is.

That review found a silent failure worth naming: on a Space the index lives in
git-lfs, and if lfs does not resolve it into the build context, ChromaDB opens a
130-byte pointer file without complaint, the container starts, the healthcheck
passes, and the Space serves an **empty index with no error anywhere**. The
Dockerfile now fails the build in that case, verified against both a real and a
fabricated pointer context.

**Latency.** README's figures — 39.6 ms retrieval in a host process, ~77 ms in
the container — were measured on an idle machine. The 2026-08-25 capture ran
while two other work streams were saturating the same four cores, and shows
101–843 ms. Those are not comparable and this report quotes neither as *the*
deployment latency; what the capture establishes is that under a saturated
machine every query still returned well inside the 5 s budget.

**Measured 2026-08-26: the container costs no detectable latency.** 20 queries ×
2 repetitions, every query sent to both targets back to back with the order
shuffled under a fixed seed, reading the server's own `total_ms` rather than
client wall-clock:

| target | p50 | p95 | mean |
|---|---|---|---|
| host process | 78.5 ms | 117.6 ms | 83.1 ms |
| container | 71.1 ms | 128.7 ms | 80.3 ms |

Paired delta, container − host: **−2.8 ms, 95 % CI [−14.2, +8.6]** over 10 000
bootstrap resamples. The interval spans zero. Both processes read a
byte-identical index — the container's `chroma.sqlite3` hashes the same as the
host's.

Interleaving is what makes this usable. The machine was not idle (Docker Desktop
and a Vite dev server were running), which is why the absolute figures sit above
the README's 39.6 ms; load that inflates one arm inflates the other inside the
same second, so **the delta is the result and the p50s are context**. This says
containerisation is not where a latency budget goes on this machine. It says
nothing about a free-tier Space: different CPU, shared tenancy and cold start are
all unmeasured. Method and conditions in
`reports/metrics/container-vs-host-latency.md`, regenerable via
`scripts/measure_container_latency.py`.

---

## 6. Engineering quality

| | |
|---|---|
| Tests | **184** — 169 fast, 15 model-backed and excluded from CI, plus 42 frontend tests under vitest. All green on this commit. |
| CI | GitHub Actions: pytest `-m "not slow"`, frontend `npm run build`, ruff |
| Deploy gate | `scripts/smoke_deploy.py <url>`, external, HTTP-only |
| Rate limiting | per-IP token bucket, separate budgets for search and heavy endpoints |
| Upload safety | SSRF guard on URL search; uploads are queries, never corpus |

**CI does not cover explainability, by construction.** The 12 model-backed tests
download 338 MB of CLIP weights and are excluded from CI. A heatmap regression
passes GitHub. That is a deliberate trade — the alternative is a multi-minute
weight download on every push — but it means `pytest -m slow` locally is the only
gate on the explainability feature, and this report states it rather than letting
a green badge imply otherwise.

**Repository hygiene.** 578 MB of stale index backups and duplicate thumbnail
directories were removed from the working tree after each was proved, via
read-only sqlite, to hold nothing the live index and thumbnails lack
(`reports/deploy/data-cleanup-2026-08-25.md`). Two stale documents that
contradicted the code were retired rather than annotated again.

---

## 7. Limitations, stated plainly

1. **5 000 images, not 118 000.** The corpus is COCO val2017. Every accuracy
   number is a 5k-benchmark number and would change on a larger corpus.
2. **Scaling the corpus and keeping this deployment are mutually exclusive**
   until one of them is redesigned. The deployment works precisely *because* the
   index is small enough to bake into the container image. 118 000 images do not
   fit that shape; they need a mounted volume or object storage, which the free
   tier does not provide. This is a genuine architectural fork, not a to-do item.
3. **Stage 2 does not improve results** and is not described as doing so.
4. **Compositional queries are weak.** Two-category phrases ("dog on a couch")
   score hit@1 25.4 % against 90.5 % for single-category phrases. A demo that
   only shows single-subject queries would be hiding this; the demo script in §8
   deliberately includes compositional ones.
5. **No live deployment exists.** The artifact is proved locally; nothing has run
   on a public URL.
6. **CI cannot catch an explainability regression.**
7. **Heatmaps are coarse** — a 7×7 grid over a 256 px thumbnail localises a
   region, not an object. ViT-B/16 would give 14×14 but would explain a model
   that did not produce the ranking, which is worse than coarse.
8. **`TRUSTED_PROXY_HOPS=1` is a guess** at how many proxies sit in front of a
   Space. If wrong, the limiter treats every visitor as one client and throttles
   the whole demo at once.
9. **Latency figures are host- and load-dependent** and this report gives ranges
   with their conditions rather than a single headline number.

---

## 8. Demo script

Queries below were run against the deployed container on 2026-08-25 and the
results are recorded verbatim in `reports/deploy/demo-capture-2026-08-25.md`.
They are known to return what the description says, on this index.

**1. `a red double decker bus`** — the baseline. Top result `000000001584`,
score 0.326. Establishes that text-to-image search works at all.

**2. `two dogs playing in the snow`** — compositional. Nothing in the index is
tagged "snow" plus "two dogs"; CLIP matches the described scene. Top result
`000000512836`, score 0.278. Note the lower score: the model is less certain,
correctly.

**3. `a person holding an umbrella in the rain`** — a relation, not an object
list. Top result `000000402774`, score 0.326.

**4. `a cat sitting inside a suitcase`** — an unusual juxtaposition, which is the
strongest argument against keyword matching. Top result `000000432468`,
score 0.325.

**5. Click the heatmap on result 1 of the bus query.** Then re-run the search as
`the wheels of a bus` and open the heatmap on the same image. The overlay moves.
This is the explainability claim, demonstrated rather than asserted — and it is
worth saying out loud that the check behind it is a byte-diff, because the
feature once looked exactly this convincing while ignoring the query.

**6. Point at the timing breakdown in the results header** — `retrieval_ms`,
`rerank_ms`, `total_candidates`. The staged pipeline is the subject of the
project and this is where it is visible.

**7. Say what stage 2 does.** `rerank_ms` is small and the ordering does not
change. That is the honest finding, and volunteering it is stronger than being
asked.

**Do not demonstrate:** anything involving a Hugging Face URL, and any claim that
the second stage improves results.

---

## 9. Pending numbers

**All five markers are closed.** Four were filled with a measurement; one was
resolved to its pre-written fallback because the measurement was not made. That
distinction is the point of having written the fallbacks in advance — a missing
number is exactly when a plausible one gets invented.

| Marker | Source | Resolution |
|---|---|---|
| prompt template effect | `reports/metrics/prompt-template.md` | **Measured.** No improvement on the primary endpoint; single template regressed single-noun P@5 by 3.17 pp, CI clear of zero. Default ships `off`. |
| ViT-L/14 rerank outcome | `reports/metrics/vitl14-rerank.md` | **Fallback taken.** The collection was not built — it needs a GPU session that has not run. Stage 2 remains a correctness pass and the question remains open. 🔴 **Reopened and closed 2026-09-07:** built on CPU, measured, **rule adopts it** (+1.58 pp, CI [+0.43, +2.77]). On in the container, off on the laptop. Second addendum, top of this report. |
| clean interleaved container-vs-host latency | `reports/metrics/container-vs-host-latency.md` | **Measured.** Paired delta −2.8 ms, 95 % CI [−14.2, +8.6]; no detectable containerisation cost. |
| `/api/stats` rerank_model fix | `backend/app.py` | **Fixed.** Reports the loaded model or `null`, with `rerank_mode` alongside; two tests assert both states; verified over HTTP in the container. |
| final test count | `pytest --collect-only` | **184** — 169 fast, 15 model-backed, plus 42 vitest. |

Also pending, not a number: image-to-image retrieval
(`/api/search/image`, `/api/search/image_url`) has never been measured against a
protocol. Part 1 §1.6 defines one. If it does not land, this report should say
plainly that the image-query modes are unmeasured, since they are demonstrable
but unquantified.

> ✅ **It landed.** `metrics/DINOV2_PROTOCOL.md` was registered in `2bb7485` before
> the first DINOv2 vector existed; `metrics/dinov2-image-search.md` carries the
> result. 500 queries, P@10 **80.9 %** against CLIP's **72.2 %** and a **3.9 %**
> random control. The image-query modes are no longer unquantified.

---

## 10. What stage 3 should be

1. **Answer the reranker question and stop.** Either ViT-L/14 beats the baseline
   and stage 2 becomes real, or it does not and the negative result is written up
   and the door closed. Both outcomes are progress; only an unanswered question
   is not.
2. **Decide the corpus fork explicitly.** Either the deployment stays free-tier
   and the corpus stays at 5 000, or the corpus grows and the deployment is
   redesigned around external storage. Drifting toward both is how a working
   demo stops working.
3. **Create the Space and run the gate against it.** The checklist exists; only
   an account is missing. Nothing about the deployment is proved until
   `smoke_deploy.py` exits 0 against a public URL.

---

## Addendum, 2026-09-16 — the project was renamed

The project is now **Multi-Stage Image Retrieval**, and the code follows it: the
query endpoints are `/api/retrieve/text`, `/api/retrieve/image` and
`/api/retrieve/image_url`, and `SearchEngine` is `RetrievalEngine` in
`backend/retrieval_engine.py`.

This report keeps the names it was submitted under. The full map, and the two
names that deliberately did not change, are in
`reports/metrics/NAMING_CHANGE_2026-09-16.md`. No measurement in this report was
re-run or edited; the rename touched no behaviour, and the suite was 335 pytest
and 200 vitest before and after it.
