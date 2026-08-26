# Project Overview — Multi-Stage Image Search

Written for an incoming agent or developer. It covers the repository layout, how
to run and test the system, how the heatmap works, and the traps that have
already caused silent failures here.

[README.md](README.md) is the user-facing document — architecture, measured
accuracy, deployment, configuration. This file is the working context that does
not belong there.

**Assumptions:**

- Python 3.10+ and Node.js on the machine.
- CLIP weights download on first backend start. CPU-only works and is what every
  number in this repo was measured on.

---

## Quick start

```powershell
# creates the backend venv, installs deps, starts backend + frontend
.\start.ps1
```

Frontend at `http://localhost:5173`, backend at `http://localhost:8000`.

Quick checks:

- Health: `GET http://localhost:8000/api/health`
- Stats: `GET http://localhost:8000/api/stats`
- Text search: `POST http://localhost:8000/api/search/text` with `{ "query": "cat", "top_k": 10 }`
- Image upload search: `POST http://localhost:8000/api/search/image` (multipart `file`)
- Image URL search: `POST http://localhost:8000/api/search/image_url` with `{ "url": "https://.../photo.jpg" }`
- Heatmap: `GET http://localhost:8000/api/images/{image_id}/heatmap?query=cat`

Or run the built container, which is what actually deploys:

```powershell
docker compose up --build      # http://localhost:8000
```

---

## Repository layout

- **backend/** — FastAPI server, search pipeline, CLIP wrappers, attention
  visualisation, data access.
  - `backend/app.py` — FastAPI entrypoint and routes, including the image-first
    flows: upload (`/api/search/image`) and image URL (`/api/search/image_url`).
  - `backend/search_engine.py` — orchestrates retrieval, re-scoring, heatmaps.
  - `backend/models/clip_encoder.py` — CLIP wrapper; holds `get_image_attention()`
    and `get_query_conditional_attention()`.
  - `backend/models/cross_encoder.py` — stage 2 scorer.
  - `backend/models/attention_viz.py` — heatmap rendering, on-disk cache under
    `data/heatmap_cache/`, and the patch-grid robustness logic.
  - `backend/ratelimit.py` — per-IP token bucket.
  - `backend/config.py` — pydantic-settings, reads `.env`.
  - `backend/requirements.txt` — Python dependencies.

- **frontend/** — React + Vite UI.
  - `frontend/src/App.jsx` — main app logic and search flows.
  - `frontend/src/components/HeatmapModal.jsx` — requests and displays overlays.
  - `frontend/src/components/ResultsGrid.jsx` / `ImageCard.jsx` — results UI.
  - `frontend/src/services/api.js` — Axios client.

- **data/** — datastore. All of it is gitignored.
  - `data/chroma_db/` — ChromaDB persistent files. One collection, `images`,
    holding 5 000 ViT-B/32 embeddings.
  - `data/thumbnails/` — 5 000 JPEG thumbnails at 256 px. **These are the only
    image files that exist.**
  - `data/images/` — **empty, and correct that way.** Its 5 000 files were
    byte-identical copies of the thumbnails and were deleted on 2026-08-25. The
    directory itself must stay: `_resolve_local_path` and `_result_to_out` both
    depend on it existing and on the thumbnail fallback behind it.
  - `data/annotations_raw/` — COCO annotations, needed by the evaluator only.

- **tests/** — pytest suite. `-m slow` marks the model-backed tests.
- **scripts/** — see below.
- **notebooks/** — Colab notebooks for indexing and evaluation.
- **reports/** — supervisor reports, deploy evidence, measurement records.
- `Dockerfile` / `docker-compose.yml` — the deployment artifact. The index is
  baked into the image.
- `start.ps1` / `start.bat` — venv setup plus backend and frontend together.

### Scripts

| Script | What it does | Needs a runtime? |
|---|---|---|
| `scripts/evaluate_retrieval.py` | Recall@K / MRR over COCO captions | loads CLIP |
| `scripts/index_images.py` | build the index from local images | loads CLIP |
| `scripts/purge_stray_entries.py` | remove wrongly-indexed uploads | opens the DB |
| `scripts/smoke_deploy.py <url>` | **the deployment gate**, over HTTP | no, HTTP only |
| `scripts/capture_demo.py <url>` | record demo query output verbatim | no, HTTP only |
| `scripts/generate_heatmap_examples.py` | render `media/heatmap_examples.png` | in-process, or `--api <url>` |
| `scripts/verify_data_cleanup.py [dir]` | prove index and thumbnails agree | no, read-only sqlite |

---

## Heatmaps

Goal: show which image regions drive the match to a **text query**.

1. `GET /api/images/{image_id}/heatmap?query={q}`.
2. `search_engine.get_heatmap(image_id, query)` resolves the local path and loads
   the image.
3. With a query, `CLIPEncoder.get_query_conditional_attention(image, query)` —
   Grad-CAM at 75 % of transformer depth. Without one, `get_image_attention()` —
   multi-layer attention rollout, query-agnostic.
4. Results are cached on disk, keyed by image id, query, model and image mtime.
5. `attention_viz.generate_heatmap_base64()` renders the overlay to base64 JPEG.

### Two traps, both of which already shipped

- **Forward hooks on `blk.attn` capture nothing.** CLIP's
  `ResidualAttentionBlock.attention()` calls `nn.MultiheadAttention` with
  `need_weights=False`, so the module returns `(output, None)`. A hook reading
  `output[-1]` gets `None`. `_collect_attention_weights()` works around this by
  temporarily replacing `attn.forward`. If you refactor that, **assert the
  captured list is non-empty** — otherwise every map silently degrades to
  `_fallback_image_attention`, which is image luminance, and the endpoint keeps
  returning a convincing picture that never saw the query.
- **Grad-CAM at the last block returns zeros.** `VisionTransformer.forward` pools
  only the CLS token, so final-block patch tokens have no downstream consumer and
  zero gradient. `GRADCAM_DEPTH = 0.75` picks a block that still influences CLS.
  Do not raise it to 1.0.

Both are covered by `tests/test_clip_attention.py`, marked `slow`.

### How to check a heatmap change — never by looking

Render **two different queries against the same image and byte-diff the output.**
One plausible overlay is not evidence; that is exactly what the fallback produced
for months. `scripts/smoke_deploy.py` does this, and
`scripts/generate_heatmap_examples.py --api <url>` produces the three-panel
evidence sheet without loading a model.

Effect size varies by image. In the committed
`media/heatmap_examples.png`, rows 2 and 3 shift obviously between query and
contrast; row 1 barely moves. The maps are query-conditional — the hashes differ —
but "conditional" does not mean "dramatic on every image".

### Resolution and grid

- Heatmaps are computed over the 256 px thumbnails, since those are the only
  files present. `data/images/` is empty.
- ViT-B/32 gives a 7×7 patch grid, coarse by construction. ViT-B/16 would give
  14×14 but would explain a model that did not produce the ranking.
- `_patch_similarity()` is kept as a Grad-CAM fallback and is noticeably noisier:
  CLIP trains only the CLS token for the joint space, so patch-level cosine
  carries a large query-agnostic component that can invert the map.

---

## Known issues and standing facts

- **Retrieval accuracy**, measured 2026-08-16 with `scripts/evaluate_retrieval.py`
  over all 5 000 images: R@1 30.4 %, R@5 55.0 %, R@10 65.9 %, MRR 0.421. Runs on
  CPU in ~3.5 min. Needs
  `data/annotations_raw/annotations/captions_val2017.json`. Colab is not
  required — only captions get encoded.
- **Stage 2 is exact re-scoring in the retrieval space, not a stronger model, and
  it is measurably inert.** It changed the top 10 for 1 query in 5 000 and moved
  no metric. In the 2026-08-25 deploy capture, every one of 40 results had
  `retrieval_score == rerank_score` to four decimals. **Do not describe it as
  improving results.** Genuine ViT-L/14 reranking activates only once an
  `images_vitl14` collection exists.
- **`/api/stats` reports the rerank model that is *loaded*, not the one
  configured** — `null` plus `"rerank_mode": "exact-cosine"` on this deployment.
  It used to echo `settings.CLIP_RERANK_MODEL` unconditionally and answer
  `"ViT-L/14"` with no reranker in the process. Fixed via
  `SearchEngine.active_rerank_model_name()`; the write-up of the defect is at
  `reports/handoff/for-part-2-stats-rerank-model.md`. Do not "restore" the
  config echo — a config value is a plan, a loaded model is a fact.
- **Uploads are queries, never corpus.** Nothing a user submits enters ChromaDB.
  An older build did index uploads; `scripts/purge_stray_entries.py` exists
  because of it.
- `notebooks/02_evaluate_pipeline.ipynb` cell 6 reranks 512-D ViT-B/32 candidates
  against a 768-D ViT-L/14 query vector. Those spaces are not comparable. Do not
  copy that cell.
- CI does **not** run the model-backed tests. A heatmap regression passes GitHub.
  Run `pytest -m slow` locally before claiming explainability still works.
- CPU-only is supported and is the deployment target. A GPU only matters for bulk
  indexing.

---

## Useful commands

```powershell
# everything except the model-backed tests — what CI runs
pytest -m "not slow"

# the model-backed tests CI skips; run these before touching attention code
pytest -m slow

# the whole suite
pytest

# frontend
cd frontend; npm run build

# prove a running deployment actually works — the only gate that counts
python scripts/smoke_deploy.py http://localhost:8000
```

---

## Working rules that have already been paid for

1. Never call stage 2 a reranker without a measurement that beats the baseline.
2. Every heatmap check compares two queries against one image and byte-diffs.
3. Benchmarks are interleaved and shuffled, never condition-by-condition. A tidy
   "+18.7 ms" measured sequentially was entirely drift; interleaved it was +0.5 ms.
4. `scripts/smoke_deploy.py <url>` is the only thing that proves a deployment.
5. A parameter in the schema is not a parameter in the behaviour. `top_k` was
   accepted, documented, and silently discarded. Assert that a documented input
   reaches the code that acts on it.
6. Uploads are queries, never corpus.
7. Green CI does not cover explainability.
