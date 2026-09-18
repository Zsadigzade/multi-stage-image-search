# Multi-Stage Image Retrieval

Retrieve images from 5,000 MS-COCO photographs with a text description, an
uploaded image, an image URL, or a camera capture — then ask the model *why* it
returned any single result and get a saliency map over that image.

Retrieval is staged: an approximate nearest-neighbour pass over a vector index,
then an exact re-scoring pass, then an on-demand query-conditioned explanation.
Everything runs on a laptop with no GPU.

**Live demo: https://zsadigzade.github.io/image-search-demo/** — runs in the
browser, nothing to install. See [Live demo](#live-demo) for what it is and how it
was checked against this backend.

![Result grid](media/results-page.png)

## Pipeline

What happens when a query arrives:

```mermaid
flowchart LR
  T["text query"] --> C["CLIP ViT-B/32<br/>text encoder"]
  U["upload / URL / camera"] --> D["DINOv2 ViT-B/14<br/>image encoder"]
  S["'find similar' on a result"] --> D
  C --> X[("ChromaDB<br/>HNSW, cosine")]
  D --> X
  X -->|"pool of candidates"| R2["stage 2 re-scoring<br/>exact cosine, or ViT-L/14 rerank"]
  R2 --> G["ranked result grid"]
  G -->|"one result, on demand"| H["saliency map<br/>CLIP grad x activation 7x7<br/>or DINOv2 patch similarity 16x16"]
```

Where the vectors come from, before any query is served:

```mermaid
flowchart LR
  A["MS-COCO val2017<br/>5,000 images"] --> B["Colab, T4<br/>notebooks/01_colab_index_coco.ipynb"]
  B --> E1["CLIP ViT-B/32 image vectors"]
  B --> E2["DINOv2 ViT-B/14 image vectors<br/>scripts/index_dinov2.py"]
  E1 --> DB[("ChromaDB on disk<br/>data/chroma_db")]
  E2 --> DB
  A --> TH["256x256 thumbnails"]
  TH --> DB
  DB --> P["static export<br/>scripts/export_pages.py<br/>scripts/export_clip_saliency.py"]
  P --> PG["GitHub Pages demo"]
  DB --> API["FastAPI backend"]
```

A hand-drawn version with the same content, plus the traps each stage hides, is
in [`reports/architecture.svg`](reports/architecture.svg) (source:
`reports/architecture.drawio`).

The HTTP surface is small:

| Method | Path | What it does |
|---|---|---|
| POST | `/api/retrieve/text` | rank the corpus against a text query |
| POST | `/api/retrieve/image` | rank against an uploaded image |
| POST | `/api/retrieve/image_url` | rank against an image fetched from a URL |
| GET | `/api/similar/{image_id}` | rank against an image already in the index |
| GET | `/api/images/{image_id}/heatmap` | explain one result for one query |
| GET | `/api/health`, `/api/stats`, `/api/metrics` | index size, loaded models, timings |

## Run it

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

1. Query `a red double decker bus`. Result 1 is `000000001584`.
2. Click it and toggle its heatmap.
3. Query `a vintage red bus`. The same image is result 1 again, so you can open
   it and compare the two maps of one photo. The shift is real but modest: the
   two overlays differ by about 11 grey levels per pixel on average.
4. Upload a photo and inspect visually similar results. This path is DINOv2, not
   CLIP, and its heatmap is DINOv2's too, on a 16x16 grid instead of 7x7.
5. Try `a person welding metal` to show the closed-domain limitation.

The heatmap endpoint takes any query for any image, and retrieval does not gate
it, so the sharpest contrast is available from the command line even though no
query returns that image:

```powershell
curl "http://localhost:8000/api/images/000000001584/heatmap?query=the%20wheels%20of%20a%20bus"
```

That moves the map about 17 grey levels against the `a red double decker bus`
map, against 11 for the in-UI pairing above.

Two warnings about picking your own pair on the day. A query that only *narrows*
another one barely moves the map: `a dog catching a frisbee` and `a frisbee`
return the same photo at rank 1 and their overlays differ by **0.15**, which
reads live as "the heatmap ignores the query". And a contrasting query usually
does not retrieve the image at all, because ranking scores the whole photo and
the dominant object wins. Check a pair before presenting it.

The UI exposes retrieval time, candidate pool, result count, model, score, and
the explanation method used for each query.

## Measured results

Every number below was produced by a script in `scripts/` against a registered
protocol in `reports/metrics/`, and the evaluators rewrite their committed run
artifacts byte-for-byte, so a changed number shows up as a diff.

**Text retrieval, captions.** 5,000 queries, one random COCO caption per image,
seed 42 (`scripts/evaluate_retrieval.py`, `reports/metrics/baseline-caption-eval.md`):

| | R@1 | R@5 | R@10 | R@50 | MRR |
|---|---|---|---|---|---|
| ViT-B/32, stage 2 = exact cosine | 30.4% | 55.0% | 65.9% | 89.0% | 0.4210 |
| ViT-L/14 reranking | 35.3% | — | — | — | — |

These land within a point of published zero-shot CLIP ViT-B/32 COCO 5k results,
which **is** the evidence that the pipeline is wired correctly: a subtle bug
lands far below its baseline, not slightly beside it. R@50 is a candidate-pool
ceiling, not a model one — exact search on a GPU gives R@50 89.4%, R@100 96.0%,
R@200 98.7%, median rank of the correct image 4
(`notebooks/04_colab_recall_ceiling.ipynb`).

**Text retrieval, phrases.** 318 queries, `eval/phrase_queries_v1.json`. This is
the real workload, and it is reported per stratum, never pooled. Recall is not
reported at all: the median COCO category covers 127 of 5,000 images, which caps
Recall@10 at 7.9% for a flawless ranker.

| Stratum | n | P@10 | hit@1 |
|---|---|---|---|
| single noun (`dog`) | 63 | 86.3% | 90.5% |
| head category (`person`) | 15 | 63.3% | 73.3% |
| pair (`dog and couch`) | 240 | **15.1%** | 25.4% |

**Image retrieval.** 500 queries, same seed and exclusions for both arms; only
the embedding space differs (`reports/metrics/dinov2-image-search.md`):

| Space | P@10 | random control |
|---|---|---|
| DINOv2 ViT-B/14 | **80.9%** | 3.9% |
| CLIP ViT-B/32 image tower | 72.2% | 3.9% |

Paired difference **+8.7 pp, CI [+6.6, +10.8]**. The rule that adopted DINOv2 was
registered before the first DINOv2 vector existed, and the CLIP arm reproduced
its previously published figure exactly, which is what says the harness did not
move.

**Explanation quality, text queries.** Pointing game over 1,200 COCO objects:
does the hottest patch land inside a ground-truth box of the queried category?
(`reports/metrics/heatmap-localisation.md`)

| Object size | random-patch control | before | after |
|---|---|---|---|
| small (<5% of the image) | 1.5% | 10.0% | **17.5%** |
| medium (5–20%) | 10.8% | 48.5% | **59.0%** |
| large (>20%) | 50.4% | 75.0% | **80.5%** |

**Never read a hit rate without its control.** 17.5% is 11x chance and 80.5% is
1.6x, so the ordering inverts depending on which you read. One patch of a 7x7
grid is 2% of the image.

**Explanation quality, image queries.** Same 1,200 objects, but queried with a
*picture* of the category rather than its name, so these numbers are not
comparable to the table above (`reports/metrics/dino-saliency.md`):

| Object size | control | CLIP, unconditional | DINOv2, 16x16 |
|---|---|---|---|
| small | 1.5% | 5.5% | **25.0%** |
| medium | 10.8% | 16.5% | **49.0%** |
| large | 50.4% | 51.0% | **81.5%** |

Read the CLIP column against the control: on large objects 51.0% against 50.4%
is a random patch. Paired difference **+27.5 pp, CI [+23.2, +31.8]**.

**Score scale.** Text top-1 scores span 0.27–0.35 and nonsense queries 0.24–0.29:
the distributions overlap, so the score cannot separate a weak query from a
meaningless one. Image-to-image is a different quantity entirely, 0.66–0.95
(`reports/metrics/score-scale.md`).

**Stage 2 and latency.** ViT-L/14 reranking was adopted under a rule registered
before the number existed: P@10 **+1.58 pp, CI [+0.43, +2.77]**. It costs +155 ms
per query and 1.9 GB of RAM, so it is on in the Docker image and off on the
laptop. The container is not measurably slower than the host: **−2.8 ms, 95% CI
[−14.2, +8.6]** over 40 paired shuffled samples.

## How the stages work

- **Text retrieval**: CLIP ViT-B/32, 512-dimensional unit vectors, ChromaDB with
  cosine distance.
- **Image retrieval**: DINOv2 ViT-B/14, its own indexed collection. The two image
  scores are not the same quantity — two unrelated COCO photos score 0.467 in
  CLIP's image space and 0.013 in DINOv2's — so the score anchors were re-measured
  in the space that answers image queries.
- **Stage 2 is two different things, and which one you get depends on where it
  runs.** On the laptop (`RUN_ME.bat`, `backend/.env`) it is exact cosine in the
  same ViT-B/32 space — a correctness pass, 1 reorder in 5,000 caption queries.
  In the Docker image it is ViT-L/14 reranking. `/api/stats` always reports the
  model that is loaded, never the one that is configured, so the running system
  tells you which it is.
- **Explanation**: CLIP gradient-times-activation at 75% of ViT depth for text
  queries, DINOv2 patch similarity for image queries. The overlay is mapped
  through the drawing model's *own* crop box, and the two models crop differently
  (CLIP resizes to 224, DINOv2 to 256).

## Repository map

| Path | What is in it |
|---|---|
| `backend/` | FastAPI app, retrieval engine, heatmap service, rate limiting, config |
| `backend/models/` | CLIP encoder, DINOv2 encoder, ViT-L/14 reranker, overlay rendering |
| `frontend/` | React 18 + Vite + Tailwind + TanStack Query; `dist/` is committed because the backend serves it |
| `scripts/` | Indexing, evaluation, calibration, export and deployment-smoke scripts |
| `tests/` | 335 pytest tests (26 more marked slow) |
| `notebooks/` | Colab notebooks: indexing, evaluation, recall ceiling |
| `eval/` | Frozen query sets used by the evaluators |
| `reports/` | Technical reference, supervisor reports, deck, architecture diagram |
| `reports/metrics/` | One file per measurement: the registered protocol, the result, and its run artifacts |
| `media/` | Screenshots used by the README and the deck |
| `data/` | Index, images, thumbnails. **Not in the repository** — see below |

## Verification

```powershell
# backend tests (26 slow tests, which download CLIP weights, are deselected)
backend\.venv\Scripts\python.exe -m pytest -m "not slow"

# frontend tests and production build
cd frontend; npm test -- --run; npm run build

# lint and format, the same versions CI pins
backend\.venv\Scripts\python.exe -m ruff check .
backend\.venv\Scripts\python.exe -m ruff format --check .

# a running deployment, over HTTP, from outside
backend\.venv\Scripts\python.exe scripts\smoke_deploy.py http://localhost:8000
```

`smoke_deploy.py` is the gate for claiming a deployment works: it checks the
index size, that the SPA does not shadow `/api`, that image URLs resolve to real
bytes, that `top_k` is honoured and its ceiling refused, that the rate limiter
answers, and that two different queries produce two byte-different heatmaps for
one image.

GitLab CI runs the backend job in `python:3.11-slim` and the frontend job in
`node:20-slim` on every push (`.gitlab-ci.yml`).

## Limits

- The corpus is COCO `val2017`: 5,000 images across 80 everyday categories.
- Ranking is relative. An out-of-domain query still returns the nearest images;
  it does not prove that a true match exists.
- Compound text queries are much weaker than single objects — 86.3% P@10 against
  15.1%, in the table above.
- The explanation is weakest exactly where it matters most: on objects under 5%
  of the image it points inside the right box 17.5% of the time. That is 11x
  chance, and still wrong four times in five.
- Heatmaps explain one selected result. They are not evidence of model certainty.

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
- Find similar ranks the stored DINOv2 vectors. Upload queries and the image heatmap
  run DINOv2 fp16 in the browser, adopted under
  `reports/metrics/BROWSER_IMAGE_ENCODER_PROTOCOL.md` on its second run: the first
  failed because transformers.js resizes images differently from the backend, so
  `frontend/src/lib/dinoPreprocess.js` ports torchvision's resize exactly.

What a first visit downloads, and when (measured in a fresh Chrome profile):

| Action | Downloads |
|---|---|
| Open the page | about 0.1 MB |
| First text search | CLIP text model 127 MB, text vectors 9 MB, ONNX runtime 4 MB |
| First *Find similar* | DINOv2 vectors 14 MB |
| First upload query, or *Show heatmap* on an image-query result | DINOv2 model 173 MB |

The browser keeps both models, so each downloads once. The image heatmap asks
before it starts the 173 MB download, since nothing else after a similar search
needs that model. Until 2026-09-18 opening the page fetched 156 MB before anything
was typed.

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
`scripts/index_images.py`. Image queries additionally need
`scripts/index_dinov2.py`.

The ChromaDB collections are still named `images` and `images_dinov2_b14`. They
live in `data/`, outside the repository, so they keep the names every index built
so far already uses.

## Further reading

The full explanation, measurements, and file map are in
[`reports/TECHNICAL_REFERENCE.md`](reports/TECHNICAL_REFERENCE.md). The short
presentation guide is [`reports/COORDINATOR_GUIDE.md`](reports/COORDINATOR_GUIDE.md).
