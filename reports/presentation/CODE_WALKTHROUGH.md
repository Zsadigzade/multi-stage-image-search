# Code walkthrough — every file, what it does, and the tricky part in it

Written to be read once before a code review and then held open during it. For each
file: **what it does**, **why it exists**, and **the one part somebody will stop on**.

Order follows the request, not the directory tree: a text query enters at
`frontend/src/App.jsx`, crosses `backend/app.py`, and is answered by
`backend/search_engine.py`.

Companion documents: [`../TECHNICAL_REFERENCE.md`](../TECHNICAL_REFERENCE.md) (the
measurements and the design account) and [`THEORY_QA.md`](THEORY_QA.md) (the theory
behind each choice).

---

## The path of one text query

```
SearchBar        user types, presses enter
App.jsx          TanStack Query fires searchText(query, topK, pool)
services/api.js  POST /api/search/text  { query, top_k, pool }
app.py           validates, calls the engine, maps dataclasses to JSON
search_engine.py stage 1: encode + ChromaDB       ~50 ms
                 stage 2: exact cosine re-score    ~0.3 ms
app.py           adds thumbnail URLs and the score scale
ResultsGrid      renders cards; clicking one opens ImagePreviewModal
                 which requests /api/images/{id}/heatmap?query=...
```

---

## backend/

### `app.py` — 553 lines, the HTTP surface

Every endpoint lives here, and nothing else does. The engine knows nothing about HTTP;
this file knows nothing about CLIP.

| Symbol | What it does |
|---|---|
| `lifespan` | Builds the `SearchEngine` **once** at startup and holds it on app state. Loading CLIP per request would cost seconds per search. |
| `_mount_media` | Mounts `data/thumbnails` and `data/images` as static file routes, skipping either if the directory is absent. |
| `_check_top_k` | Rejects `top_k` above `MAX_TOP_K` and above the pool with **422**, rather than silently clamping. |
| `TextQuery`, `SearchResultOut`, `SearchResponseOut` | Pydantic models. The request models are where length limits and types are enforced before any model runs. |
| `_result_to_out`, `_response_to_out` | Convert internal dataclasses to the wire shape, and attach `thumbnail_url`. |
| `_require_engine` | Returns the engine or raises 503. One place, so no endpoint can forget the index might be missing. |
| `search_text`, `search_image`, `search_image_url`, `search_similar` | The four query modes. |
| `_load_and_prepare_image_from_bytes` | Decodes an upload defensively: content type, size cap, `Image.open` in a try, EXIF-safe RGB conversion. |
| `_assert_fetchable_url` | **SSRF guard** for image-URL search — scheme allow-list, DNS resolution, and a refusal for private, loopback and link-local addresses. |
| `get_heatmap` | Stage 3, on demand. Returns the overlay **and** `localised` + a reason when there is nothing to draw. |
| `get_stats` | Reports what is actually loaded: rerank model or `null`, the saliency method, score anchors, localisation figures with controls. |
| `get_metrics`, `_nearest_rank` | p50/p95 per stage over a rolling window, **with the sample count**, because a percentile over three samples means nothing. |

**The part somebody will stop on:** `_assert_fetchable_url`. Fetching a URL the user
supplies is a server-side request forgery hole unless the resolved address is checked —
`http://169.254.169.254/` is a cloud metadata endpoint, and `http://localhost:8000/` is
this server. The check resolves the hostname first and refuses private ranges, because a
public name can resolve to a private address.

**Likely question — "why is `top_k` a 422 and not just clamped?"** Because silently
returning 24 results to a request for 60 makes the API lie about what it did. The ceiling
is the candidate pool: stage 2 can only reorder what stage 1 fetched.

---

### `search_engine.py` — 725 lines, the three stages

The heart of the project. Loads the models once, owns the ChromaDB collection, times each
stage, and caches heatmaps.

| Symbol | What it does |
|---|---|
| `SearchEngine.__init__` | Loads the retrieval encoder; opens the Chroma collection with `hnsw:space = cosine`; loads the ViT-L/14 reranker **only if** the `images_vitl14` collection exists. |
| `active_rerank_model_name`, `rerank_mode` | Report the reranker's own state, never the config value. `settings.CLIP_RERANK_MODEL` says "ViT-L/14" even when nothing was loaded. |
| `_new_metrics`, `_record_search` | Rolling 200-sample latency deques, one per stage. Metric failures never break a search. |
| `search_text`, `search_image`, `search_similar` | The three modes, each: encode → Chroma → re-score → `_finish`. |
| `_drop_candidate` | Removes the query image from its own "more like this" results, filtering **ids, metadatas, distances and embeddings by the same indices** — dropping from one list only would give every later result its neighbour's filename and score. |
| `_effective_top_k`, `_effective_pool` | Clamp `top_k` to the pool and the pool to `MAX_POOL = 200`. |
| `_finish` | Measures `total_ms` **once** and uses it for both the response and the metrics, so the two readings can never disagree. |
| `_heatmap_cache_key` | Hashes image id, query, model, file mtime **and `RENDER_VERSION`**. |
| `get_heatmap` | Cache lookup, saliency, informativeness check, render, cache write. |
| `_sweep_heatmap_cache` | Evicts old cache files once every 50 writes, not on every request. |

**The part somebody will stop on:** `RENDER_VERSION` inside the cache key. When the
geometry fix landed, none of the other key inputs moved — same image, same query, same
model — so every heatmap cached before the fix would have gone on being served **with the
bug in it**, and nothing in the cache said which entries were which. A fixed bug still
serving its old output is worse than an unfixed one, because the tests pass.

**Second stop: two cache paths, `<hash>.jpg` and `<hash>-flat.jpg`.** The "this query does
not localise here" flag has to survive the cache. Reading back only the JPEG would silently
promote a suppressed map into an ordinary one on the next request.

**Likely question — "why is stage 2 timed separately?"** Because it is 0.3 ms against
stage 1's ~50 ms, and that ratio *is* the finding on slide 11. Inside one total it is
invisible.

---

### `models/clip_encoder.py` — 384 lines, everything that touches the network

| Symbol | What it does |
|---|---|
| `prompt_variants`, `_configured_template_mode` | Prompt templating (`off` / `single` / `ensemble`). Measured and left **off** — the single template regressed single-noun P@5 by 3.2 pp. |
| `encode_text` | Tokenise, encode, L2-normalise. In a templating mode: encode each variant, average, re-normalise. |
| `encode_image`, `encode_images_batch`, `encode_image_path` | The image side; batching is what makes Colab indexing feasible. |
| `compute_similarity`, `compute_similarities_batch` | CLIP's own logit-scaled score, used by the evaluators. |
| `_collect_attention_weights` | Captures the attention matrix of every block. |
| `get_image_attention` | **Attention rollout** (Abnar & Zuidema 2020) — used when there is no query. |
| `_patch_embeddings` | One embedding per patch in the shared space, by running `ln_post` and `proj` over *all* tokens instead of only CLS. |
| `get_query_conditional_attention` | **The query-conditional saliency.** Gradient × activation at 75 % depth. |
| `_patch_similarity` | Backup map when the gradient path fails; noisier, and the docstring says why. |

**The part somebody will stop on:** `_collect_attention_weights` monkey-patches
`blk.attn.forward`. CLIP's blocks call `MultiheadAttention` with `need_weights=False`, so
the weights are discarded *before* a forward hook could see them and the hook receives
`None`. The wrapper turns `need_weights` back on, records the matrix, and the `finally`
block restores every original function — including when the forward pass raises.

**Second stop: `layer = int(len(blocks) * GRADCAM_DEPTH)` → block 9 of 12.** At the last
block the patch tokens feed nothing downstream (only CLS is projected), so their gradient
is **exactly zero** and the map is empty. Early blocks are noise.

**Third stop: `positive = cam.clamp(min=0)`, then `if positive.max() <= 0: positive = cam`.**
A query matching nothing in the image has no positive patch. Returning the clipped array
would hand the renderer all zeros; returning the unclipped one lets `is_informative` see
the truth and suppress the overlay.

---

### `models/attention_viz.py` — 236 lines, patch scores → a picture

| Symbol | What it does |
|---|---|
| `RENDER_VERSION` | Bumped when the drawing changes; part of the cache key. |
| `is_informative` | Is this map pointing at anything? False when nothing is positive, or when the top three patches hold **< 20 %** of the positive weight. |
| `crop_box` | Which pixels of the original image the model actually received. |
| `patch_centre` | Where one patch's centre lands in image pixels — used by the pointing-game harness to score against ground-truth boxes. |
| `generate_heatmap` | Normalise, reshape to 7×7, resize **onto the crop box**, colourise, blend, dim the discarded bands. |
| `image_to_base64`, `generate_heatmap_base64` | JPEG encoding for the API. |

**The part somebody will stop on:** `crop_box`, and the one line that used to be
`cv2.resize(heatmap_small, (orig_w, orig_h))`. CLIP resizes the short side to 224 and then
centre-crops 224×224, so on a 640×426 image **33.4 % of the width never reaches the
model**. Stretching the 7×7 grid over the full image displaced the rightmost patch by
**92 px** — and by **0 px** on square and portrait images, which is why the symptom was
"some results look wrong" and why nobody caught it by looking.

**Second stop: `MIN_TOP3_MASS = 0.20`.** A threshold chosen on the tuning half of the
sample and never on the reporting half, so the published hit rate is a measurement rather
than a fit.

**Likely question — "why dim outside the crop instead of cropping the picture?"** The user
searched for the whole photo and should see the whole photo; but nothing outside that box
was an input to the map, so it must not look as though it was.

---

### `models/cross_encoder.py` — 127 lines, stage 2

Picks its mode at construction: `vit-l14` when both a ViT-L/14 encoder **and** a matching
collection exist, otherwise `exact-cosine`. 768-D vectors cannot be compared with 512-D
ones, so both must be present or neither.

- `rerank_by_text` reuses the query embedding stage 1 already computed — encoding it twice
  would cost about as much as the entire retrieval stage. It cannot be reused in
  `vit-l14` mode, because there the query must be encoded into the 768-D space.
- `_score_with_rerank_model` returns `None` if any candidate is missing from the rerank
  collection, and the caller falls back to exact cosine. A partial rerank would mix two
  incomparable score scales in one ranking.

**Likely question — "so is this a reranker?"** No. In `exact-cosine` mode it re-scores
ANN output in the *same* space, so it can only fix near-ties. Measured: 1 reorder in 5 000
caption queries, 0 in 318 phrase queries. The docs, the code and `/api/stats` all call it
a correctness pass.

---

### `config.py` — 156 lines

`pydantic-settings`; every value can be overridden from `.env`. Notable defaults:
`RETRIEVAL_TOP_K = 50` (the pool every published number was measured at),
`PROMPT_TEMPLATE_MODE = "off"` (measured, and off because it did not help),
`LOAD_RERANK_MODEL = True` (permission, not a promise — the model still loads only if its
collection exists), `RATE_LIMIT_ENABLED = True`. A `field_validator` rejects an unknown
template mode at startup rather than at first query.

### `ratelimit.py` — 288 lines

Per-IP token bucket with two policies: `search` (60/min, burst 20) and `heavy` (30/min,
burst 10) for uploads and heatmaps. `classify_path` decides which applies; `/api/health`,
`/media/` and the SPA's assets are unlimited.

**The part somebody will stop on:** `client_key` reads `X-Forwarded-For` **from the
right**, and only when `TRUST_FORWARDED_FOR` is set. Each proxy appends, so the leftmost
entry is whatever the caller typed — trusting it would give every request a fresh bucket
and disable the limiter completely. With no proxy in front, the header is just user input,
so it is ignored.

### `score_scale.py` — 75 lines

Loads the measured score anchors from committed run data. If the file is missing or
malformed it returns `None`, the API reports `null`, and the UI shows the raw cosine —
**a guessed scale would be indistinguishable from a measured one on screen**.

### `heatmap_quality.py` — 66 lines

Loads the pointing-game figures so `/api/stats` can serve them **with their controls**.
The API refuses to publish a hit rate without the chance rate beside it.

### `pipeline.py` — 142 lines

The local indexer: walk a directory, encode in batches, write vectors and metadata to
Chroma, generate 256×256 thumbnails. Used by `scripts/index_images.py`; the shipped index
was built by the Colab notebook instead, because CPU indexing of 5 000 images is hours.

---

## frontend/src/

### `App.jsx` — 371 lines

Owns the mode (text / upload / URL / similar), the result count, the candidate pool, and
the selected result. TanStack Query handles fetching, caching and in-flight state; the
query key comes from `buildSearchQueryKey` so that changing the pool or `top_k` is a new
query rather than a stale hit.

`POOL_SIZES` stops at 200 for the reason the recall curve gives, and the default entry is
`null` — meaning *let the server decide* — so the client cannot drift from the value every
published number was measured at.

### `lib/search.js` — 225 lines, the unit-tested logic

Pure functions, no React: `looksLikeImageUrl`, `buildSearchQueryKey`, `canSearch`,
`describeQuery`, `describeError`, `heatmapQueryFor`, `scaleModeFor`, `scoreStrength`,
`splitQueryTerms`, `overlappingIds`. Everything that could be wrong in a way a screenshot
would not show lives here, which is why 92 frontend tests exist at all.

`scoreStrength` is the same arithmetic as `score_scale.to_strength` on the server, so the
bar can move without a round trip; a Python test and a JS test pin the same numbers.

### Components

| File | Role |
|---|---|
| `SearchBar.jsx` | Input, mode switch, upload and URL entry; announces which mode it is in — it used to switch silently when a pasted link ended in `.jpg`. |
| `ResultsGrid.jsx` | Layout only. |
| `ImageCard.jsx` | One result: thumbnail, the score bar against measured anchors, and **one** score, not two. |
| `ImagePreviewModal.jsx` | Full image, the heatmap request, and the `localised: false` message when there is no map to draw. |
| `PipelineStats.jsx` | Per-search stage timings and **"stage 2 reordered N of M results"** — the honest verdict, visible in the product. |
| `QueryBreakdown.jsx` | Runs each term of a multi-term query separately and shows the overlap. It exists *because* two-term P@10 is 15.1 %: it makes the system's real weakness inspectable instead of mysterious. |
| `SkeletonGrid.jsx` | Loading placeholder. |
| `services/api.js` | Axios client; `top_k` and `pool` are optional everywhere so omitting them uses the measured defaults. |

---

## scripts/

| Script | What it does | Why it is written the way it is |
|---|---|---|
| `evaluate_retrieval.py` | Caption benchmark (5 000, one right answer) and phrase benchmark (318, set-valued), plus **parity mode**. | Asserts the index id-hash, so a number can never be attributed to the wrong index. |
| `build_query_set.py` | Builds the 318-query phrase set from COCO instance annotations, stratified, seed 42, committed. | The query set is data in the repo, not generated at run time, so results are comparable across runs. |
| `evaluate_image_search.py` | Image→image P@10 **with a random control**. | Drops the query from its own results; excludes 15 head categories from relevance. |
| `evaluate_heatmap.py` | The pointing game: 1 200 objects, strata, tuning/reporting split. | Implements a protocol committed **before** the script existed. |
| `compare_runs.py` | Paired, per-query comparison of two runs with a bootstrap CI. | Comparing two means hides the noise; these runs differ in one setting, so they are paired. |
| `measure_score_anchors.py` | Measures the real/nonsense score distributions and writes them as data. | A number pasted into JSX cannot be re-derived and quietly goes wrong. |
| `measure_container_latency.py` | Host vs container, **interleaved and shuffled**, paired delta. | Run one condition then the other and you measure the order — an earlier version produced a tidy +18.7 ms that was pure machine drift. |
| `smoke_deploy.py` | The deployment gate, over real HTTP from outside. | Checks the limiter refuses a flood and that two queries give two byte-different heatmaps. |
| `index_images.py` | CPU indexing entry point (wraps `backend/pipeline.py`). | |
| `import_vitl14.py` | Imports the ViT-L/14 `.npz` from Colab into a second collection. | The notebook exports plain vectors, not a Chroma folder, so the import is reproducible and diffable. |
| `capture_demo.py`, `capture_screenshots.py`, `generate_heatmap_examples.py` | Regenerate the documentation's evidence against a running server. | A stale screenshot contradicts the docs more loudly than a stale paragraph. |
| `purge_stray_entries.py`, `verify_data_cleanup.py` | Remove index entries an older upload path added; verify nothing unique is deleted. | The bug they clean up after is the reason uploads are queries and never corpus. |
| `run_me.ps1` | The launcher behind `RUN_ME.bat`: checks Python, the venv, the index, the port, and `/api/health` before opening a browser. | It refuses to start rather than starting into a broken state. |

---

## notebooks/

| Notebook | Status |
|---|---|
| `01_colab_index_coco.ipynb` | **Built the shipped index.** Downloads COCO, encodes 5 000 images on a T4, writes ChromaDB to Drive. |
| `02_evaluate_pipeline.ipynb` | Early Recall@K / MRR evaluation with matplotlib figures. Superseded by `scripts/evaluate_retrieval.py`, kept because it is what the first numbers came from. |
| `03_colab_index_vitl14.ipynb` | Builds the 768-D space so stage 2 can become a real reranker. **Written, never run.** |
| `04_colab_recall_ceiling.ipynb` | Exact brute-force recall@K curve. Deterministic: a third run on a different VM produced bit-for-bit identical output. |

---

## tests/ — 213 fast + 15 model-backed pytest, 92 vitest

| File | Pins |
|---|---|
| `conftest.py` | Fixtures; the slow marker that separates model-backed tests. |
| `test_api.py` | Endpoint contracts, validation, error codes. |
| `test_serving.py` | The SPA mount does not shadow `/api`; media URLs resolve. |
| `test_top_k.py` | `top_k` honoured; its ceiling refused with 422; pool interaction. |
| `test_similar.py` | Query image excluded from its own results; unknown id → 404. |
| `test_engine_internals.py` | Cache key composition, metrics recording, `_drop_candidate` index alignment. |
| `test_attention_viz.py` | `crop_box` geometry per aspect ratio; `is_informative` boundaries. |
| `test_clip_attention.py` | Model-backed: attention capture actually returns weights; the query changes the map. |
| `test_cross_encoder.py`, `test_rerank_characterization.py` | Mode selection, fallback when the rerank collection is incomplete, and the characterisation of stage 2's behaviour **before** it was changed. |
| `test_score_scale.py` | Anchor loading, malformed-file handling, and the arithmetic shared with the frontend. |
| `test_ratelimit.py` | Bucket refill, `classify_path`, and `X-Forwarded-For` read from the right. |
| `test_evaluation.py` | The evaluator's own metric code — Recall@K, MRR and P@K on synthetic rankings with known answers. |

**Likely question — "do the tests actually catch anything?"** The characterisation tests
exist specifically to make a behaviour change *visible* rather than silent, and
`test_evaluation.py` is there because a benchmark with a bug in its own metric would
produce confident wrong numbers. The guard that mattered most, though, is not a unit
test — it is `smoke_deploy.py` running over HTTP, and even that was **necessary and not
sufficient**: it passed throughout the months the heatmap was misregistered.

---

## Root and deployment

| File | Role |
|---|---|
| `Dockerfile` | Three stages: `node:20-slim` builds the SPA, `python:3.11-slim` builds the venv, and a third `python:3.11-slim` runtime copies both in and runs as a non-root `user`. The index is baked in (82 MB). |
| `docker-compose.yml` | One service, port 8000. |
| `RUN_ME.bat` / `scripts/run_me.ps1` | The Windows launcher. `RUN_ME.bat` is the wrapper to hand a reviewer; the PowerShell script does the checks, the venv and the start. |
| `pyproject.toml` | ruff configuration and pytest markers. |
| `.gitlab-ci.yml` | lint, fast pytest, frontend tests on every push. |
| `eval/phrase_queries_v1.json` | The 318-query benchmark, committed as data. |
| `reports/` | Every measurement, its protocol, and its raw run output. |
| `data/` | **Not in the repository** — 94 MB. The launcher detects its absence and refuses to start with instructions. |

---

## Two honest notes about the code itself

1. **Three docstrings in `clip_encoder.py` and `search_engine.py` still say "Grad-CAM"**
   for the method the API correctly reports as `gradient x activation`. Textbook
   channel-weighted Grad-CAM was implemented, measured, and **not adopted** (+0.8 pp, CI
   spanning zero). The naming in the API and the docs is the accurate one; those
   docstrings are drift worth fixing.

2. **AI assistance was used while writing parts of this code**, in the same way
   documentation and textbooks were: to learn an unfamiliar API and to draft. What is
   defensible is not the typing but the engineering — the protocols committed before the
   runs, the controls beside every hit rate, the negative results kept rather than
   deleted, and the fact that every claim in this repository can be re-derived by running
   a named command. No third-party project's code was copied into it.
