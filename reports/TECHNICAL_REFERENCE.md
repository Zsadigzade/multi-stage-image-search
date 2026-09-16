# Technical Reference and File Guide

This document is a study guide for understanding the project before the
presentation. Read **Runtime flow** first, then the file maps. Files marked
**historical** explain how the project was measured or evolved; they are not
required at runtime.

## 1. What the project does

This is an evaluated, zero-shot image-search system over 5,000 MS-COCO images.
A user can search with text, an uploaded image, an image URL, or a camera capture.
The system retrieves similar images, re-scores the candidates, and can generate
an explanation heatmap for one selected result.

It does not train or fine-tune a model. The engineering contribution is the
complete measured pipeline: offline indexing, fast retrieval, exact candidate
re-scoring, image-query search, query-dependent explanations, a usable UI, and
tests for failure-prone parts of visual search.

## 2. Runtime flow

```text
user input
   |
   v
React SearchBar -> useImageRetrieval -> services/api.js
   |
   v
Vite proxy -> FastAPI route -> RetrievalEngine
   |
   +--> text: CLIP text embedding -> ChromaDB images collection
   |
   +--> image: DINOv2 image embedding -> DINOv2 collection
   |
   v
approximate candidates -> exact cosine re-score -> response JSON
   |
   v
React results grid -> selected result -> heatmap request
   |
   v
HeatmapService -> model-specific attention -> attention_viz renderer -> cached JPEG
```

### Request sequence

1. `frontend/src/main.jsx` mounts React and provides TanStack Query.
2. `App.jsx` composes the page and passes search actions to `SearchBar`.
3. `SearchBar` submits text, upload, URL, or camera input.
4. `useImageRetrieval.js` chooses a mode and calls `services/api.js`.
5. Vite forwards `/api` and `/media` to FastAPI during development.
6. `backend/app.py` serves the route. One `RetrievalEngine` is created during
   application lifespan and stored in `engine_state.py`.
7. The route validates input, obtains the engine, and runs blocking model/index
   work in a threadpool.
8. `RetrievalEngine` selects the retrieval space, runs stage 1, runs stage 2,
   records timings, and serialises result data.
9. For image queries, the query embedding is stored in `query_refs.py` so a later
   heatmap request can reuse it.
10. The frontend renders `ResultsGrid`. Opening a result mounts
    `ImagePreviewModal`, which requests one heatmap.
11. `HeatmapService` selects the correct explanation method and image geometry.
12. `attention_viz.py` renders the overlay, writes/reads the cache, and returns
    base64 image data plus method and quality metadata.

## 3. Root and deployment files

- **`RUN_ME.bat`**: Double-click Windows launcher. It delegates to
  `scripts/run_me.ps1` and keeps the terminal open so startup errors remain visible.
- **`scripts/run_me.ps1`**: Validates Python, data/index presence, port availability,
  backend health, and frontend build before launching the local demo.
- **`Dockerfile`**: Multi-stage deployment build. It builds the React bundle,
  installs CPU Python dependencies, preloads model weights, copies the index and
  measurements, checks that data is real rather than Git LFS pointers, and serves
  the final app as a non-root user.
- **`docker-compose.yml`**: Runs the Docker image locally on port 8000 and disables
  trusted forwarded IP headers because there is no reverse proxy in local Compose.
- **`pyproject.toml`**: Python project metadata, pytest path configuration, and
  Ruff rules. Runtime dependencies remain in `backend/requirements.txt`.
- **`README.md`**: Short user-facing setup and demo guide.
- **`.gitignore`**: Excludes local environments, caches, generated data, model
  artifacts, and other files that should not be committed.

## 4. Backend file map

### Application and configuration

- **`backend/app.py`**: FastAPI application assembly. Creates the lifespan,
  logging, CORS, rate-limit middleware, media mounts, route registration, and
  optional serving of the built React app.
- **`backend/config.py`**: Pydantic settings and deterministic paths. Defines
  model names, index locations, upload limits, heatmap cache settings, and rate
  limits. Relative paths are resolved from the repository root.
- **`backend/engine_state.py`**: Owns the global engine reference and readiness
  checks. Routes use it to distinguish a loading engine from an empty index.
- **`backend/requirements.txt`**: Runtime Python dependencies, including FastAPI,
  PyTorch, OpenCV, ChromaDB, CLIP, and Transformers/DINOv2.
- **`backend/.env`**: Local settings file when present. It is environment-specific
  and should not contain secrets committed to the repository.

### Search orchestration and domain contracts

- **`backend/retrieval_engine.py`**: Main coordinator. Loads model/index services,
  performs text and image retrieval, invokes stage 2, records timings, resolves
  image paths, stores query references, and dispatches heatmaps.
- **`backend/pipeline.py`**: Local batch indexing pipeline. Discovers images,
  encodes CLIP vectors, writes Chroma metadata, and creates thumbnails.
- **`backend/image_index.py`**: ChromaDB access layer. Opens collections,
  validates their dimensions/counts, performs cosine queries, removes candidates,
  and resolves indexed image files.
- **`backend/api_schemas.py`**: Pydantic request/response contracts. Validates
  `top_k` and pool combinations, converts internal result objects into API JSON,
  and builds public media URLs.
- **`backend/retrieval_types.py`**: Shared dataclasses, enums, heatmap method names,
  result fields, and domain-specific errors. This keeps route and engine contracts
  consistent.
- **`backend/cross_encoder.py`**: Stage 2 scorer. Default mode is exact cosine
  in the same retrieval space; an optional ViT-L/14 collection enables a true
  alternate-space scorer.
- **`backend/score_scale.py`**: Loads measured score floor/ceiling anchors for
  text and image searches. The UI uses these to show relative score strength,
  never as a percentage.

### Input safety, state, and operations

- **`backend/image_intake.py`**: Decodes uploads, resizes images, fetches image
  URLs, enforces size/time limits, and validates public addresses and redirects
  to reduce SSRF risk.
- **`backend/query_refs.py`**: Bounded thread-safe LRU-like storage for image
  query embeddings. It gives a later heatmap request a stable `query_ref` without
  keeping the uploaded file itself.
- **`backend/metrics.py`**: Thread-safe rolling latency samples and counters for
  text, image, similar, and heatmap requests.
- **`backend/ratelimit.py`**: Per-client token buckets, with separate normal and
  heavy policies. Handles forwarded client IPs without trusting spoofed headers.
- **`backend/heatmap_quality.py`**: Loads measured localisation results and
  controls so `/api/stats` can explain what quality number belongs to which map.

### Heatmap service and model implementations

- **`backend/heatmap_service.py`**: Heatmap application layer. Chooses CLIP or
  DINOv2 explanation method, decides thumbnail versus original render image,
  builds cache keys, rejects flat maps, records metrics, and evicts old cache files.
- **`backend/models/__init__.py`**: Re-exports the public encoder and heatmap
  functions used by the rest of the backend.
- **`backend/models/clip_encoder.py`**: Loads CLIP; encodes text and images;
  handles prompt modes; extracts patch features; computes attention rollout and
  query-conditioned gradient-times-activation maps; cleans up gradients/hooks.
- **`backend/models/dino_encoder.py`**: Loads DINOv2; creates normalised CLS
  embeddings for image search; creates patch embeddings and patch-similarity maps
  for image-query explanations.
- **`backend/models/cross_encoder.py`**: See the stage 2 description above. It
  keeps exact cosine and optional ViT-L/14 scoring behind one interface.
- **`backend/models/attention_viz.py`**: Converts patch scores into a displayed
  image. It owns model crop geometry, patch-to-pixel mapping, concentration checks,
  adaptive display scaling, speckle removal, the blue-to-warm palette, opacity,
  crop boundary, JPEG encoding, and the renderer fingerprint that invalidates old
  cache entries after visual changes.

### HTTP routes

- **`backend/routes/__init__.py`**: Exports route routers for application setup.
- **`backend/routes/retrieval.py`**: Text, upload, URL, and similar-image endpoints.
  Performs request validation, image-space checks, threadpool dispatch, and maps
  domain exceptions to HTTP responses.
- **`backend/routes/images.py`**: `GET /api/images/{image_id}/heatmap`.
  Accepts a text query or stored `query_ref`, calls the engine, and returns the
  base64 heatmap plus method/localisation metadata.
- **`backend/routes/system.py`**: `GET /api/health`, `/api/stats`, and
  `/api/metrics`. Exposes readiness, indexed count, loaded models, score anchors,
  heatmap methods, and latency percentiles.

## 5. Frontend file map

### Entry, state, and API

- **`frontend/index.html`**: Browser HTML shell and React mount point.
- **`frontend/src/main.jsx`**: React entry. Creates the TanStack Query client and
  renders `App` inside its provider.
- **`frontend/src/App.jsx`**: Page coordinator. Polls stats, connects the search
  hook to UI components, decides empty/loading/error/results states, opens the
  preview modal, and starts similar-image searches.
- **`frontend/src/services/api.js`**: Axios client for search, stats, health,
  image, similar, and heatmap endpoints.
- **`frontend/src/services/browserApi.js`**: The same seven functions answered in the
  browser, for the static live demo: exact cosine over exported vectors, the text
  heatmap as a precomputed basis times the query vector, and backend-shaped responses
  and error statuses so the UI cannot tell the two apart. Dependencies are injected.
- **`frontend/src/services/pagesApi.js`**: Wires `browserApi` to the real browser:
  fetches the exported index, loads the ONNX encoders with transformers.js, decodes
  thumbnails and encodes the overlay as JPEG. `vite build --mode pages` substitutes it
  for `api.js`; no other build imports it.
- **`frontend/src/lib/heatmapRenderer.js`**: Port of `render_overlay`, following
  numpy's float32 rules, Python's rounding and OpenCV's bicubic kernel; held to the
  backend's pixels by fixtures in `lib/__fixtures__/renderer.json`.
- **`frontend/src/lib/float16.js`**: Decodes the half-precision saliency files.
- **`frontend/src/lib/dinoPreprocess.js`**: DINOv2's input as the backend builds it:
  torchvision's fixed-point uint8 bicubic resize with antialiasing, truncating centre
  crop, ImageNet normalisation. Checksum fixtures from the real processor.
- **`frontend/src/hooks/useImageRetrieval.js`**: Owns search state and TanStack Query
  calls for text, upload, URL, and similar modes. Also stores query previews,
  top-k, pool, and breakdown state.
- **`frontend/src/lib/retrieval.js`**: Pure search helpers: mode constants, query keys,
  input validation, query descriptions, error messages, score scaling, term
  splitting, and overlap detection. Its pure functions are easy to test.
- **`frontend/src/constants.js`**: Demo queries, top-k options, candidate-pool
  options, mode labels, and icons.

### Components

- **`frontend/src/components/SearchBar.jsx`**: Text submission on Enter/button,
  image URL detection, upload input, drag-and-drop, camera capture, preview, and
  clear action.
- **`frontend/src/components/EmptyState.jsx`**: First-screen explanation,
  capability cues, example searches, and the closed-domain warning.
- **`frontend/src/components/ResultsGrid.jsx`**: Responsive result grid and
  staggered entrance animation. Delegates each item to `ImageCard`.
- **`frontend/src/components/ImageCard.jsx`**: Lazy thumbnail, rank, score bar,
  inspect action, heatmap action, similar-search action, and image error fallback.
- **`frontend/src/components/ImagePreviewModal.jsx`**: Full image and heatmap
  viewer. Handles heatmap loading/error states, method notes, scores, original
  image link, similar search, Escape, focus trapping, focus restoration, and body
  scroll locking.
- **`frontend/src/components/PipelineStats.jsx`**: Displays candidate pool,
  shown result count, stage timings, retrieval model, and stage 2 reorder count.
  Details are expandable so technical data does not dominate the result task.
- **`frontend/src/components/QueryBreakdown.jsx`**: Runs individual terms from a
  compound query and highlights images shared by the separate result sets.
- **`frontend/src/components/ModeChip.jsx`**: Shows active search mode and explains
  automatic URL/image interpretation or offers text fallback.
- **`frontend/src/components/ScoreNote.jsx`**: Explains that scores are cosine
  similarities and shows the measured band for the active query type.
- **`frontend/src/components/HeatmapNote.jsx`**: Method-specific explanation,
  localisation result, control comparison, and non-localised warning.
- **`frontend/src/components/ErrorCard.jsx`**: User-facing messages for rate limits,
  missing indexes, unavailable services, and rejected requests.
- **`frontend/src/components/SkeletonGrid.jsx`**: Loading placeholders while search
  results are being fetched.

### Styling and build files

- **`frontend/src/index.css`**: Tailwind layers plus shared cards, buttons, fields,
  focus rings, scrollbar styling, typography rules, and reduced-motion handling.
- **`frontend/package.json`**: Frontend dependencies and `dev`, `build`, `preview`,
  and `test` commands.
- **`frontend/package-lock.json`**: Exact npm dependency resolution for repeatable
  installs.
- **`frontend/vite.config.js`**: Vite React plugin, Vitest jsdom configuration,
  and development proxies for `/api` and `/media`.
- **`frontend/tailwind.config.js`**: Ink/paper/graphite/signal palette, fonts,
  micro text sizes, and custom animations.
- **`frontend/postcss.config.js`**: Connects Tailwind and Autoprefixer to Vite.
- **`frontend/vitest.setup.js`**: Testing Library and browser-environment setup.
- **`frontend/dist/`**: Built static bundle served by `RUN_ME.bat` and the backend.
  Source changes require `npm run build` before the launcher reflects them.

## 6. Test file map

### Shared test support

- **`tests/conftest.py`**: Shared fixtures, fake engines, test clients, image
  fixtures, and model doubles. It lets most API tests run without loading weights.

### Backend tests

- **`tests/test_api.py`**: Health, stats, metrics, search endpoints, uploads,
  heatmaps, validation, and readiness failures.
- **`tests/test_top_k.py`**: Result-count requests, candidate-pool ceilings, and
  agreement between schema and runtime behavior.
- **`tests/test_rerank_characterization.py`**: Ranking order, metadata alignment,
  score rounding, effective top-k, and stage 2 behavior.
- **`tests/test_similar.py`**: Similar-search self-exclusion, vector reuse,
  unknown IDs, and endpoint behavior.
- **`tests/test_image_space.py`**: DINOv2 collection availability and encoder
  selection for image queries.
- **`tests/test_cross_encoder.py`**: Exact-cosine and optional ViT-L/14 scorer modes.
- **`tests/test_dino_encoder.py`**: DINOv2 dimensions, normalisation, batching,
  patch maps, and query/reference sensitivity. Requires Transformers and model
  weights, so it may be unavailable in a minimal environment.
- **`tests/test_clip_attention.py`**: CLIP rollout, query dependence, selected
  transformer block, fallbacks, and gradient cleanup.
- **`tests/test_attention_viz.py`**: Heatmap geometry, crop alignment, patch
  placement, informativeness, display scaling, palette, opacity, and rendering.
- **`tests/test_engine_internals.py`**: Metrics, cache eviction/fingerprints,
  method selection, and query-specific cache isolation.
- **`tests/test_query_refs.py`**: Stable query-reference IDs, retrieval, and
  bounded-capacity eviction.
- **`tests/test_ratelimit.py`**: Token bucket math, proxy handling, spoof resistance,
  and middleware behavior.
- **`tests/test_score_scale.py`**: Measured-anchor loading and score-strength bands.
- **`tests/test_serving.py`**: Media fallback paths and static-file mounts.
- **`tests/test_config_paths.py`**: Relative and absolute repository path behavior.
- **`tests/test_evaluation.py`**: Prompt modes and evaluation metric helpers.
- **`tests/test_image_space.py`**: Image index/model availability checks.

### Frontend tests

- **`frontend/src/App.test.jsx`**: Page composition, empty state, search success,
  score note, pipeline panel, and error behavior.
- **`frontend/src/components/SearchBar.test.jsx`**: Text, upload, clear, and input
  interaction contracts.
- **`frontend/src/components/ImageCard.test.jsx`**: Preview, heatmap, similar,
  score, rank, and error behavior.
- **`frontend/src/components/ImagePreviewModal.test.jsx`**: Heatmap loading,
  method text, controls, keyboard close, and image details.
- **`frontend/src/components/PipelineStats.test.jsx`**: Summary, expansion,
  timings, model labels, and pickers.
- **`frontend/src/components/QueryBreakdown.test.jsx`**: Term searches and overlap
  highlighting.
- **`frontend/src/components/EmptyState.test.jsx`**: Corpus scope and example
  query behavior.
- **`frontend/src/lib/search.test.js`**: Pure mode, query, score, and term helpers.

## 7. Scripts and what they produce

### Indexing and data maintenance

- **`scripts/index_images.py`**: Indexes local images with CLIP and creates metadata.
- **`scripts/index_dinov2.py`**: Builds the DINOv2 image-query collection.
- **`scripts/encode_vitl14.py`**: Encodes alternate ViT-L/14 vectors.
- **`scripts/import_vitl14.py`**: Imports saved ViT-L/14 `.npz` vectors into Chroma.
- **`scripts/purge_stray_entries.py`**: Removes entries outside the intended corpus.
- **`scripts/verify_data_cleanup.py`**: Checks index/filesystem cleanup consistency.
- **`scripts/run_me.ps1`**: PowerShell launcher helper used by the demo workflow.

### Query and evaluation scripts

- **`scripts/build_query_set.py`**: Creates reproducible phrase-query datasets.
- **`scripts/evaluate_retrieval.py`**: Caption/phrase retrieval metrics and stage
  comparisons.
- **`scripts/evaluate_image_search.py`**: Paired image-query CLIP/DINOv2 accuracy.
- **`scripts/evaluate_query_resolution.py`**: Tests image-query resolution choices.
- **`scripts/evaluate_heatmap.py`**: Text heatmap pointing-game experiments.
- **`scripts/evaluate_dino_saliency.py`**: DINOv2 saliency localisation experiments.
- **`scripts/measure_corpus_scope.py`**: Measures category and vocabulary coverage.
- **`scripts/measure_score_anchors.py`**: Creates UI score floor/ceiling anchors.
- **`scripts/compare_runs.py`**: Compares saved metric runs and confidence intervals.
- **`scripts/compare_deployments.py`**: Compares live deployment rankings/responses.

### Heatmap calibration scripts

- **`scripts/measure_saliency_coverage.py`**: Evaluates painted area and object
  coverage rules.
- **`scripts/measure_overlay_intensity.py`**: Calibrates overlay alpha and floor.
- **`scripts/measure_overlay_visibility.py`**: Measures whether overlays are visible.
- **`scripts/measure_speckle.py`**: Measures isolated-patch noise.
- **`scripts/calibrate_informative.py`**: Selects the map informativeness threshold.
- **`scripts/calibrate_display_floor.py`**: Historical/superseded display-floor
  calibration; retained because it documents a measured decision.
- **`scripts/calibrate_overlay_legibility.py`**: Compares visual legibility options.
- **`scripts/diagnose_heatmap_category.py`**: Produces category/query diagnostics.

### Deployment and presentation

- **`scripts/smoke_deploy.py`**: External HTTP smoke test for readiness, search
  modes, media, heatmaps, limits, and rate limiting.
- **`scripts/measure_container_latency.py`**: Deployment latency samples and
  confidence intervals.
- **`scripts/capture_demo.py`**: Captures representative API outputs.
- **`scripts/capture_screenshots.py`**: Uses Playwright to capture UI screenshots.
- **`scripts/generate_heatmap_examples.py`**: Generates heatmap example sheets.
- **`scripts/render_architecture.py`**: Renders the editable architecture diagram.

### Static live demo

- **`scripts/export_pages.py`**: Writes `data/pages/`: the CLIP and DINOv2 vectors in
  one row order, the manifest naming the adopted browser encoders, the page stats, and
  the thumbnails. Leaves the saliency maps alone.
- **`scripts/export_clip_saliency.py`**: Per-image 49x512 saliency basis by
  forward-mode differentiation; `basis @ text` is `explain_query`'s map.
- **`scripts/export_renderer_fixtures.py`**: Golden pixels from `render_overlay` for
  the browser renderer's tests.
- **`scripts/export_preprocess_fixtures.py`**: Checksums of the DINOv2 processor's
  crops for the browser preprocessing tests.
- **`scripts/measure_browser_text_encoder.py`**,
  **`scripts/measure_browser_image_encoder.py`** and its browser half
  **`scripts/measure_browser_image_encoder.js`**: The measurements that decide which
  ONNX exports the site may use, under the two `BROWSER_*_PROTOCOL.md` rules.
- **`scripts/deploy_pages.sh`**: Builds the static site and pushes it to the GitHub
  Pages repository; refuses uncommitted source or missing maps.

## 8. Notebooks and data

### Notebooks

- **`notebooks/01_colab_index_coco.ipynb`**: Original Colab workflow that
  downloads COCO, encodes 5,000 images, writes ChromaDB, and exports thumbnails.
- **`notebooks/02_evaluate_pipeline.ipynb`**: Historical early retrieval and
  ViT-L/14 experiment.
- **`notebooks/03_colab_index_vitl14.ipynb`**: Builds alternate ViT-L/14 vectors.
- **`notebooks/04_colab_recall_ceiling.ipynb`**: Brute-force Recall@K ceiling
  experiment separating pool misses from ranking errors.

### Data directories

- **`data/chroma_db/`**: Persistent CLIP Chroma collection.
- **`data/images/`**: Optional full-size source images.
- **`data/thumbnails/`**: Indexed thumbnails used for model-space heatmaps.
- **`data/val2017/` and `data/val2017_originals/`**: COCO image variants when
  supplied locally.
- **`data/heatmap_cache/`**: Generated overlay cache.
- **`data/vitl14_val2017.npz`**: Saved alternate-space vectors when available.
- **`data/annotations_raw/`**: Raw annotation inputs for query/evaluation builds.
- **`logs/` and `media/`**: Runtime logs and documentation/demo images.

The index and media data may be ignored or supplied separately. A code-only clone
can start successfully but return no useful results. Check `/api/health` and look
for `indexed_images: 5000`.

## 9. Reports and documentation

- **`README.md`**: Short setup, demo, architecture, limits, and verification guide.
- **`reports/TECHNICAL_REFERENCE.md`**: This file; complete source/file study guide.
- **`reports/COORDINATOR_GUIDE.md`**: One-minute explanation, demo script, key
  numbers, likely questions, and presentation code pointers.
- **`reports/SUPERVISOR_REPORT_STAGE1.md`**: Earlier progress report; historical.
- **`reports/SUPERVISOR_REPORT_STAGE2.md`**: Measured/deployment report; historical
  values may be superseded by current metrics.
- **`reports/architecture.drawio`**: Editable architecture diagram source.
- **`reports/architecture.svg`**: Rendered architecture diagram.
- **`reports/presentation/`**: Slide source, generated deck, theory Q&A, and code
  walkthrough. Useful for presentation preparation, not runtime.
- **`reports/metrics/`**: Protocols, measured results, controls, calibration
  records, and raw JSON runs. These are the evidence behind numerical claims.

## 10. Main design decisions to explain

### Why two models?

CLIP maps text and images into a shared space, so it supports text-to-image
search. DINOv2 gives better measured image-query retrieval and explains that path
with patch similarity in its own space.

### Is stage 2 a reranker?

Not by default. It is exact cosine re-scoring in the same embedding space. It can
fix approximate ordering among retrieved candidates but cannot recover an image
that HNSW never returned. Measured: 1 reorder in 5,000 caption queries, 0 in 318
phrase queries.

ViT-L/14 is an alternate-space path and in that mode it *is* a reranker — a
different, larger model in 768-D, reordering 5000/5000 caption and 318/318 phrase
queries. It was adopted on 2026-09-07 under a rule registered in `ab4c677` before
the collection existed: primary P@10 +1.58 pp, CI [+0.43, +2.77]; caption R@1
30.4 → 35.3 %; R@50 unmoved, which is the check that a reranker only reorders its
own pool. **The pair stratum does not move** — a larger encoder of the same shape
does not fix composition.

Whether it is switched on is a separate decision from whether the rule adopted it.
`Dockerfile` sets `LOAD_RERANK_MODEL=True`; `backend/.env`, which is what
`RUN_ME.bat` reads, sets `False`, because the model costs +155 ms of text encoding
on every query and 1.9 GB resident with a 4.8 GB load peak. So the container
reranks and the laptop does not. `/api/stats` reports the model that is loaded,
never the one that is configured.

### Why is the heatmap generated on demand?

Attention extraction is much more expensive than a normal search and is useful
for one inspected result, not every result in the grid.

### Does a hot area prove understanding?

No. It is a localisation aid, not confidence, probability, or causal proof. The
project reports controls, separates text/image methods, and refuses
non-informative maps.

### Why does an unsupported query still return results?

Nearest-neighbour search ranks the available corpus. This system has no calibrated
“no match” threshold, so it states the closed-domain limitation instead of
pretending the nearest image is a true match.

### Why are compound queries weaker?

CLIP embeds the complete phrase as one vector. A phrase containing two objects
can land between the concepts rather than at their intersection. This is measured
by the gap between single-noun and two-term P@10.

## 11. Measured results

| Measurement                          |                                 Result |
| ------------------------------------ | -------------------------------------: |
| Caption retrieval R@1 / R@10         |                          30.4% / 65.9% |
| Caption MRR                          |                                 0.4210 |
| Single-noun P@10                     |                                  86.3% |
| Two-term P@10                        |                                  15.1% |
| Image-query P@10, DINOv2             |                                  80.9% |
| Image-query P@10, compared CLIP path |                                  72.2% |
| Text heatmap pointing game           | 17.5% small, 59.0% medium, 80.5% large |
| Image heatmap pointing game          | 25.0% small, 49.0% medium, 81.5% large |

Text and image saliency numbers are different tasks and must not be presented as
one directly comparable metric. Detailed protocols are in `reports/metrics/`.

## 12. Verification

```powershell
# Backend; requires backend dependencies and model dependencies for slow tests
pytest -q

# Frontend
cd frontend
npm test -- --run
npm run build
```

Run the demo with `RUN_ME.bat`. For a short spoken presentation plan, read
`reports/COORDINATOR_GUIDE.md` after this document.
