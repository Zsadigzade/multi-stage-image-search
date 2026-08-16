# Project Overview — Multi-Stage Image Search

This README is written for an incoming AI agent (or developer) who will work on the project. It explains the repository layout, how to run and test the system locally, how the heatmap feature works (current implementation and fallbacks), known issues, and suggested next tasks.

**Purpose:**
- Provide clear, actionable context so an agent can start making changes, write tests, or extend functionality without manual handover.

**Assumptions:**
- You have access to this workspace on a machine with Python 3.10+ and Node.js installed.
- Large ML models (CLIP) are downloaded/installed when starting the backend; a CPU-only config is supported but slower.

---

**Quick Start**
- From repository root, recommended flow:

```powershell
# create backend venv and install deps (start.ps1 will do this automatically)
.\start.ps1
```

- After `start.ps1` completes, open frontend at: `http://localhost:5173`
- Example quick checks:
  - Health: `GET http://localhost:8000/api/health`
  - Stats: `GET http://localhost:8000/api/stats`
  - Text search (example): `POST http://localhost:8000/api/search/text` with JSON `{ "query": "cat", "top_k": 10 }`
  - Image upload search: `POST http://localhost:8000/api/search/image` (multipart `file`)
  - Image URL search: `POST http://localhost:8000/api/search/image_url` with JSON `{ "url": "https://.../photo.jpg" }`
  - Heatmap: `GET http://localhost:8000/api/images/{image_id}/heatmap?query=cat`

---

**Repository Layout (high level)**
- **backend/** — FastAPI server, search pipeline, CLIP wrappers, attention visualization, data access.
  - `backend/app.py` — FastAPI entrypoint and API routes.
    - `backend/app.py` — FastAPI entrypoint and API routes. Now supports image-first flow: upload (`/api/search/image`) and image URL (`/api/search/image_url`). Uploaded images are persisted to `data/images/` and indexed automatically.
  - `backend/search_engine.py` — Orchestrates retrieval, reranking, heatmap generation.
  - `backend/models/clip_encoder.py` — CLIP wrapper; contains `get_image_attention()` and `get_query_conditional_attention()`.
  - `backend/models/attention_viz.py` — Heatmap rendering and robustness logic.
    - `backend/models/attention_viz.py` — Heatmap rendering and robustness logic. Heatmaps are cached on-disk under `data/heatmap_cache/` to speed repeated requests.
  - `backend/requirements.txt` — Python dependencies.
  - `backend/.env` — runtime configuration (created from `.env.example`).

- **frontend/** — React + Vite UI.
  - `frontend/src/App.jsx` — Main app logic and search flows.
  - `frontend/src/components/HeatmapModal.jsx` — Modal that requests heatmaps and displays overlay.
  - `frontend/src/components/ResultsGrid.jsx` / `ImageCard.jsx` — Search results UI.
  - `frontend/src/services/api.js` — Axios client for backend endpoints.

- **data/** — Datastore and assets.
  - `data/chroma_db/` — ChromaDB persistent client files (indexed embeddings/metadata).
  - `data/thumbnails/` — JPEG thumbnails used by frontend.
  - `data/images/` — Full-resolution images (optional but recommended).

- **notebooks/** — Colab notebooks used for indexing and evaluation.
  - `notebooks/01_colab_index_coco.ipynb` — Indexing pipeline run in Colab (produces embeddings, metadata, thumbnails).

- `start.ps1` / `start.bat` — Orchestrator to create venv, install deps, and start backend & frontend.
- `NEXT_ACTIONS.md` — Project next-steps and high-level plan (human-readable).

Links to important files:
- [backend/app.py](backend/app.py)
- [backend/search_engine.py](backend/search_engine.py)
- [backend/models/clip_encoder.py](backend/models/clip_encoder.py)
- [backend/models/attention_viz.py](backend/models/attention_viz.py)
- [frontend/src/components/HeatmapModal.jsx](frontend/src/components/HeatmapModal.jsx)
- [frontend/src/App.jsx](frontend/src/App.jsx)
- [notebooks/01_colab_index_coco.ipynb](notebooks/01_colab_index_coco.ipynb)

---

**Heatmap Implementation (current)**
- Goal: show which image regions are important for matching an image to a *text query* (query-conditional heatmap).
- Pipeline summary:
  1. `GET /api/images/{image_id}/heatmap?query={q}` called by frontend when user requests heatmap.
  2. `search_engine.get_heatmap(image_id, query)` resolves local path and loads image.
  3. If `query` provided, it calls `CLIPEncoder.get_query_conditional_attention(image, query)` — Grad-CAM at 75% of transformer depth. Otherwise `get_image_attention()` — multi-layer Attention Rollout, query-agnostic.
  4. Heatmap responses are cached on-disk (keyed by image id, query, model and image mtime) to avoid recomputing for repeated requests.
  5. `attention_viz.generate_heatmap_base64()` creates a JPEG overlay and returns base64.

**Two traps in this code — both have already caused silent failures:**
- **Forward hooks on `blk.attn` capture nothing.** CLIP's `ResidualAttentionBlock.attention()` calls `nn.MultiheadAttention` with `need_weights=False`, so the module returns `(output, None)`. Any hook reading `output[-1]` gets `None`. `_collect_attention_weights()` works around this by temporarily replacing `attn.forward`. If you refactor that, assert the captured list is non-empty — otherwise every map silently degrades to `_fallback_image_attention`, which is just image luminance, and the endpoint keeps returning a convincing picture.
- **Grad-CAM at the last block returns zeros.** `VisionTransformer.forward` pools only the CLS token, so final-block patch tokens have no downstream consumer and zero gradient. `GRADCAM_DEPTH = 0.75` picks a block that still influences CLS. Do not raise it to 1.0.

Both are covered by `tests/test_clip_attention.py` (marked `slow`; run `pytest -m slow`).

**Quality tradeoffs / recommendations**
- Thumbnails are lower resolution; heatmap over thumbnails will be less detailed than with full images. `data/images/` is populated, so full-resolution is used by default.
- ViT-B/32 gives a 7×7 grid — coarse by construction. ViT-B/16 would give 14×14 but would explain a model that did not produce the ranking.
- `_patch_similarity()` (patch tokens projected into the joint space) is kept as a Grad-CAM fallback. It is noticeably noisier: CLIP trains only the CLS token for the joint space, so patch-level cosine carries a large query-agnostic component that can invert the map.

---

**Known Issues / TODOs**
- Retrieval accuracy measured 2026-08-16 with `scripts/evaluate_retrieval.py` over all 5000 images: R@1 30.4%, R@5 55.0%, R@10 65.9%, MRR 0.421. Runs on CPU in ~3.5 min; needs `data/annotations_raw/annotations/captions_val2017.json` (gitignored, 252MB source zip). Colab is not required — only captions are encoded.
- Stage 2 is exact re-scoring in the retrieval space, not a stronger model, and it is measurably inert: it changed the top 10 for 1 query in 5000 and moved no metric. Do not describe it as improving results. Genuine ViT-L/14 reranking activates only when an `images_vitl14` ChromaDB collection exists.
- `notebooks/02_evaluate_pipeline.ipynb` cell 6 reranks by scoring 512-D ViT-B/32 candidates against a 768-D ViT-L/14 query vector. Those spaces are not comparable; do not copy that cell.
- CLIP models are large — CPU-only mode supported but slow; GPU recommended for bulk indexing.
- Some attention handling depends on CLIP implementation details — confirm the model version in `requirements.txt` matches runtime.

---

**Useful Commands**
- Start system (PowerShell):

```powershell
.\start.ps1
```

- Run backend tests (quick checks):

```powershell
python test_backend_fixes.py
```

- Health endpoint (curl):

```bash
curl http://localhost:8000/api/health
```

---

**Suggested Next Tasks for an AI Agent**
1. Validate endpoints end-to-end and write integration tests (health, search, heatmap).
2. Add CI to run tests automatically — CI workflow included at `.github/workflows/ci.yml`.
2. Improve `get_query_conditional_attention()` to use rollout over multiple transformer layers.
3. Add unit tests for `attention_viz.generate_heatmap()` with variable patch sizes.
4. Add an API cache for generated heatmaps to avoid recomputing for repeated requests (store base64 in a small LRU cache or on-disk thumbnail).
5. Add telemetry/logging for heatmap generation failures and durations.

---

If you want, I can also:
- Run the backend and perform a smoke test of the heatmap endpoint for a specific `image_id`.
- Add a small integration test suite and CI job.

