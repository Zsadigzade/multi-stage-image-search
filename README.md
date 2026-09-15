# Multi-Stage Image Search

Search 5,000 MS-COCO images with text, an uploaded image, an image URL, or a
camera capture. Results use CLIP or DINOv2 embeddings, exact cosine re-scoring,
and an on-demand query-conditioned heatmap.

**Live demo: https://zsadigzade.github.io/image-search-demo/** — runs in the
browser, nothing to install. See [Live demo](#live-demo) for what it is and how it
was checked against this backend.

## Run the demo

### Windows

Double-click `RUN_ME.bat`. It checks Python, the image index, the port, and the
health endpoint before opening `http://localhost:8000`.

Requirements: Python 3.10+, about 1.5 GB free disk, and internet access on the
first run for model downloads. Later runs use the local model cache.

### Docker

```bash
docker compose up --build
```

Then open `http://localhost:8000`.

### Development

```powershell
# API
cd backend
.venv\Scripts\uvicorn.exe app:app --reload --port 8000

# Frontend, in another terminal
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` and `/media` to the backend.

## Quick demo

1. Search `a red double decker bus`. Result 1 is `000000001584`.
2. Click it and toggle its heatmap.
3. Search `a vintage red bus`. The same image is result 1 again, so you can open
   it and compare the two maps of one photo. The shift is real but modest: the
   two overlays differ by about 11 grey levels per pixel on average.
4. Upload a photo and inspect visually similar results. This path is DINOv2, not
   CLIP, and its heatmap is DINOv2's too, on a 16x16 grid instead of 7x7.
5. Try `a person welding metal` to show the closed-domain limitation.

The heatmap endpoint takes any query for any image, and retrieval does not gate
it, so the sharpest contrast is available from the command line even though no
search returns that image:

```powershell
curl "http://localhost:8000/api/images/000000001584/heatmap?query=the%20wheels%20of%20a%20bus"
```

That moves the map about 17 grey levels against the `a red double decker bus`
map, against 11 for the in-UI pairing above.

Two warnings about picking your own pair on the day. A query that only *narrows*
another one barely moves the map: `a dog catching a frisbee` and `a frisbee`
return the same photo at rank 1 and their overlays differ by **0.15**, which
reads live as "the heatmap ignores the query". And a contrasting query usually
does not retrieve the image at all, because retrieval ranks the whole photo and
the dominant object wins. Check a pair before presenting it.

The UI exposes retrieval time, candidate pool, result count, model, score, and
the explanation method used for each query.

## Architecture

```text
text query ──> CLIP ViT-B/32 ──┐
                                ├─> ChromaDB approximate retrieval
image query ─> DINOv2 ──────────┘              │
                                               ▼
                                  exact cosine re-scoring
                                               │
                                               ▼
                                      ranked result grid
                                               │
                                     on-demand heatmap
```

- Text retrieval: CLIP ViT-B/32, 512-dimensional unit vectors.
- Image retrieval: DINOv2 ViT-B/14, its own indexed collection.
- Stage 2 is two different things, and which one you get depends on where it
  runs. On the laptop (`RUN_ME.bat`, `backend/.env`) it is exact cosine in the
  same ViT-B/32 space — a **correctness pass**, 1 reorder in 5,000 caption
  queries. In the Docker image it is **ViT-L/14 reranking**, adopted 2026-09-07
  under a rule registered before the number existed (P@10 +1.58 pp, CI
  [+0.43, +2.77]); it is off by default because it costs +155 ms per query and
  1.9 GB of RAM. `/api/stats` always reports the model that is loaded, never the
  one that is configured, so the running system tells you which it is.
- Explanation: CLIP gradient-times-activation for text, DINOv2 patch similarity
  for image queries.
- Storage: persistent ChromaDB with cosine distance.
- Backend: FastAPI. Frontend: React, Vite, Tailwind, TanStack Query.

## Important limits

- The corpus is COCO `val2017`: 5,000 images across 80 everyday categories.
- Ranking is relative. An out-of-domain query still returns nearest images; it
  does not prove that a true match exists.
- Compound text queries are weaker than single objects. Published P@10 is
  86.3% for single nouns and 15.1% for two-term phrases.
- Image-query P@10 is 80.9% with DINOv2 versus 72.2% with the compared CLIP path.
- Heatmaps explain one selected result and are not evidence of model certainty.

## Live demo

The permanent demo is a static build of the same interface, served by GitHub Pages
from a separate repository that holds only the build output
(`Zsadigzade/image-search-demo`). No free host runs PyTorch, so the models run in
the visitor's browser with transformers.js 3.8.1:

- Text queries are encoded by the fp16 ONNX export of CLIP ViT-B/32 and ranked by
  exact cosine over 5,000 precomputed vectors. The export was adopted under
  `reports/metrics/BROWSER_TEXT_ENCODER_PROTOCOL.md`: identical top result on
  318/318 phrases.
- The text heatmap is the backend's method, not an approximation of it. The map is
  `sum(tokens * gradient)`, the gradient is linear in the text vector, and so each
  image ships a precomputed 49x512 basis (`scripts/export_clip_saliency.py`) that the
  browser multiplies by the query. `frontend/src/lib/heatmapRenderer.js` is a port of
  `render_overlay` tested against its pixels.
- Find similar ranks the stored DINOv2 vectors. Upload search and the image heatmap run
  DINOv2 fp16 in the browser, adopted under
  `reports/metrics/BROWSER_IMAGE_ENCODER_PROTOCOL.md` on its second run: the first
  failed because transformers.js resizes images differently from the backend, so
  `frontend/src/lib/dinoPreprocess.js` ports torchvision's resize exactly.

Build and publish:

```powershell
backend\.venv\Scripts\python.exe scripts\export_pages.py          # index, vectors, thumbnails
backend\.venv\Scripts\python.exe scripts\export_clip_saliency.py  # ~1 h on CPU, resumable
bash scripts/deploy_pages.sh                                      # build, then push the site repo
```

## Data and index

The repository may contain code without a populated index because `data/` is
ignored. Check:

```powershell
curl http://localhost:8000/api/health
```

An `indexed_images` value of `5000` means the demo data is ready. For a new
index, see `notebooks/01_colab_index_coco.ipynb` and
`scripts/index_images.py`. Image-query support additionally needs
`scripts/index_dinov2.py`.

## Verification

```powershell
pytest -q
cd frontend; npm test -- --run; npm run build
```

The full explanation, measurements, and file map are in
`reports/TECHNICAL_REFERENCE.md`. The short presentation guide is
`reports/COORDINATOR_GUIDE.md`.
