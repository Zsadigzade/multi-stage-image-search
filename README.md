# Multi-Stage Image Search

Semantic image search over MS-COCO: type a description, get ranked images back, and
ask the model *why* it picked any one of them. CLIP embeddings in ChromaDB for
retrieval, exact re-scoring for ordering, and Grad-CAM over the vision transformer
for a query-conditional explanation of each result.

Runs on a laptop with no GPU. The 5 000-image index answers a text query in about
**40 ms**.

![Search results](media/results-page.png)

---

## What it does

- **Text search** — "a red double decker bus" ranks 5 000 COCO images by CLIP similarity.
- **Image search** — upload a photo or paste an image URL to find visually similar images.
- **Explainability** — for any result, overlay a heatmap showing which regions drove the
  match *for that specific query*.

## How it works

```
query ──▶ Stage 1: retrieval        CLIP ViT-B/32 text encoder → ChromaDB (HNSW, cosine)
          5 000 images → top 50                                          ~40 ms
              │
              ▼
          Stage 2: re-scoring       exact cosine over the retrieved candidates
          top 50 → top 10                                                <1 ms
              │
              ▼
          Stage 3: explanation      Grad-CAM on the ViT, on demand per image
          one image → heatmap                                    ~335 ms / 9 ms cached
```

**Stage 1** encodes the query once and hands it to ChromaDB, which searches 5 000
pre-computed image embeddings with approximate nearest neighbours. Image embeddings are
generated ahead of time in Colab, so a normal text search runs no image inference at all.

**Stage 2 is a correctness pass, not a stronger model — and at this index size it is
very nearly a no-op.** ChromaDB's HNSW index is approximate, so this stage re-scores the
retrieved candidates with exact cosine similarity in the same ViT-B/32 space, which can
reorder near-ties the index got wrong. Measured over 5 000 queries, it changed the top 10
for **1 of them**, and moved no metric at all (see below). At 5 000 images HNSW is
already returning the exact order. Kept because it costs 0.2 ms — it reuses the query
vector from stage 1 — and because it becomes load-bearing as the index grows and the
approximation degrades.

A genuinely stronger reranker is wired but not enabled: if a ChromaDB collection named
`images_vitl14` exists, stage 2 switches to scoring against 768-D ViT-L/14 embeddings
instead, and the ViT-L/14 model is loaded for it. Building that collection means
re-indexing the corpus with ViT-L/14 in Colab. Until then the rerank model is not
loaded, because a 600 MB model whose embedding space has nothing to compare against
is just occupied RAM.

**Stage 3** backpropagates the image-text similarity into an intermediate transformer
block and weights each patch by gradient × activation. See below for why the layer
choice matters.

## Explainability

Same image, two different queries. The map moves:

![Query-conditional heatmaps](media/heatmap_examples.png)

Left: the retrieved image. Middle: the heatmap for the query that retrieved it.
Right: the heatmap for an unrelated query, as a control.

Regenerate these yourself:

```powershell
python scripts/generate_heatmap_examples.py
```

Two implementation details that are easy to get wrong, both learned the hard way here:

- **Attention hooks on CLIP capture nothing.** `ResidualAttentionBlock.attention()`
  calls `nn.MultiheadAttention` with `need_weights=False`, so the module returns
  `(output, None)` and a forward hook sees no weights. Reading attention requires
  temporarily wrapping `attn.forward` to force `need_weights=True`. Without that, the
  code silently falls through to whatever fallback exists and still returns a
  plausible-looking image — which is exactly what happened in this project until the
  behaviour was tested rather than eyeballed.
- **Grad-CAM must read an intermediate block.** `VisionTransformer.forward` pools only
  the CLS token, so at the final block the patch tokens feed nothing downstream and
  their gradient is exactly zero. Grad-CAM there returns a blank map. This
  implementation reads at 75 % of depth, which localised the queried object on every
  sample tested; the last two blocks gave zero or inverted maps.

**Limitations.** ViT-B/32 has a 7×7 patch grid, so a heatmap is 49 values upscaled to
the full image — good enough to see *where*, too coarse for object boundaries. The map
explains the retrieval model, not the reranker. For queries that match nothing in the
image, the map is noise; that is honest behaviour, not a bug.

A second, query-agnostic map is available via multi-layer Attention Rollout
(`get_image_attention`), used when no query is supplied.

## Measured performance

5 000 COCO val2017 images, CPU only (no GPU), median of 10 queries after warm-up:

| Stage | Time |
|---|---|
| Retrieval (encode + ANN search) | 39.6 ms |
| Re-scoring | 0.2 ms |
| **Total text search** | **39.9 ms** |
| Heatmap, first request | ~335 ms |
| Heatmap, cached | ~9 ms |
| Engine startup (model load + DB open) | 2.3 s |

Read `/api/metrics` while the server runs for live figures.

The result count does not move these numbers. Stage 1 always retrieves
`RETRIEVAL_TOP_K` candidates regardless of how many results are asked for, so
returning 50 instead of 10 costs **+0.5 ms** — measured interleaved, 30 queries
per condition, because a naive sequential run showed a spurious +18.7 ms that
was entirely drift.

Inside the container on this Windows/Docker host the same queries run at about
77 ms rather than 40 ms. That gap is virtualisation overhead, not a regression:
it is present at every result count.

## Retrieval accuracy

Text-to-image retrieval over all 5 000 indexed images. One randomly chosen COCO caption
per image is used as the query, and the metric is where that image ranks:

| Metric | Stage 1 | + Stage 2 |
|---|---|---|
| Recall@1 | 30.4 % | 30.4 % |
| Recall@5 | 55.0 % | 55.0 % |
| Recall@10 | 65.9 % | 65.9 % |
| MRR | 0.421 | 0.421 |

5 000 queries, seed 42, MRR over a 50-candidate pool (a miss scores 0). Reproduce:

```powershell
python scripts/evaluate_retrieval.py --n 0
```

Two things worth reading off this table.

**The numbers are in the right place.** Zero-shot CLIP ViT-B/32 on COCO 5k text-to-image
is reported at roughly 30 % R@1 and 66 % R@10 in the literature, and this index lands
within about a point of that. That is a useful signal that indexing, storage and querying
are wired correctly — an embedding pipeline with a subtle bug (wrong normalisation,
mismatched preprocessing, drifted model) typically lands far below its published baseline
rather than slightly off it.

**Stage 2 does nothing measurable here.** It changed the top 10 for 1 query out of 5 000
and moved no metric. Reporting it as a "reranking stage" that improves results would be
false; it is retained as cheap insurance for larger indexes, where HNSW's approximation
actually starts to cost recall. Whether ViT-L/14 reranking helps is a separate open
question that needs the `images_vitl14` collection to answer.

The evaluation runs entirely on CPU: only captions are encoded, and image embeddings are
already indexed. No GPU or Colab session is needed.

## Quick start

Requires Python 3.10+ and Node 18+.

```powershell
.\start.ps1          # creates the venv, installs deps, starts backend + frontend
```

Then open <http://localhost:5173>. The backend serves on port 8000 and Vite proxies
`/api` and `/media` to it.

Or run the deployed image instead, which needs only Docker and serves everything on
one port:

```powershell
docker compose up --build     # then open http://localhost:8000
```

You need an index before searching. Either:

- **Use the prepared COCO index** — run `notebooks/01_colab_index_coco.ipynb` in Colab
  (T4 GPU, ~20 min for val2017) and download the resulting `chroma_db` and
  `thumbnails` into `data/`.
- **Index your own folder** — `python scripts/index_images.py <folder>`.

`data/images/` is optional and currently empty. It is where full-resolution
originals go if you have them; heatmaps are then computed on those instead of on
the 256 px thumbnails, and results link to them. Without it every image URL
resolves to the thumbnail, which is what the deployed build does — the copies
that used to sit there were byte-identical to the thumbnails, so they were 67 MB
that bought nothing.

## Deployment

The container is one process on one port: uvicorn serves the API, the `/media`
files and the built React bundle from the same origin, so there is no CORS
configuration and no second service. The 5 000-image index (82 MB) and the CLIP
weights (338 MB) are both baked into the image, so a cold start reads local files
rather than waiting on a CDN.

Proof that the built image actually works, rather than merely builds:
[reports/deploy/smoke-2026-08-25.md](reports/deploy/smoke-2026-08-25.md). The
build fails if the index arrives as git-lfs pointer files, which would otherwise
produce a green build serving an empty index.

```powershell
docker compose up --build                          # build and run locally on :8000
python scripts/smoke_deploy.py http://localhost:8000
```

`smoke_deploy.py` is the gate: it checks the index really holds 5 000 images, that
the SPA is served without shadowing `/api`, that every image URL the API hands the
browser resolves to actual bytes, that the rate limiter refuses a flood — and that
two different queries produce two byte-different heatmaps. That last check is the
point of the script. A heatmap that silently ignores its query still renders a
convincing picture, which is exactly how the original bug survived for months.

### Hugging Face Spaces

The image is shaped for a free Docker Space: it runs as UID 1000, reads `$PORT`,
and trusts `X-Forwarded-For` because the platform terminates TLS in front of the
container. `docker-compose.yml` overrides that flag back to `False`, since with no
proxy in front the header is whatever the caller claims.

One-time setup:

1. Create a **Docker** Space and clone it next to this repo.
2. Commit the index into the Space with git-lfs. It is gitignored here and never
   travels through CI, so this is a one-time manual push — run it from the Space
   clone, not from this repo:
   ```bash
   cd <space-clone>
   git lfs install
   git lfs track "data/thumbnails/**" "data/chroma_db/**"
   mkdir -p data
   cp -r <this-repo>/data/chroma_db <this-repo>/data/thumbnails data/
   git add .gitattributes data
   git commit -m "Add COCO val2017 index"
   git push
   ```
   Check `git lfs ls-files | wc -l` afterwards — it should report about 5 000
   files. A count of zero means the tracking rules were added after the files
   were staged, and the index has just been committed as plain text.
3. In the GitHub repo, add a write-scoped Hugging Face token as the `HF_TOKEN`
   secret and the Space id (`owner/name`) as the `HF_SPACE` variable.

After that, `.github/workflows/deploy-hf.yml` pushes code to the Space on every
green `main`. It syncs code only and excludes `data/`, so a deploy cannot blank
the index — a Space that builds perfectly and then serves zero images is the
failure mode worth engineering against. Until both settings exist the workflow
reports "not configured" and succeeds, leaving CI green.

Verify a deploy the same way as a local one:

```powershell
python scripts/smoke_deploy.py https://<owner>-<space>.hf.space
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | liveness + index size |
| `GET /api/stats` | index size, device, and the models actually loaded — `rerank_model` is `null` with `rerank_mode: "exact-cosine"` unless a ViT-L/14 collection exists, rather than echoing the configured name |
| `GET /api/metrics` | rolling search and heatmap latencies |
| `POST /api/search/text` | `{"query": "a dog", "top_k": 24}` |
| `POST /api/search/image` | multipart upload; `?top_k=` in the query string |
| `POST /api/search/image_url` | `{"url": "https://...", "top_k": 24}` |
| `GET /api/images/{id}/heatmap?query=...` | base64 JPEG overlay |

Uploaded and fetched images are treated as **queries only** — they are never written
into the index. An earlier version added every upload to ChromaDB, which meant any
search could silently grow the corpus and invalidate accuracy measurements.
`scripts/purge_stray_entries.py` removes entries left behind by that behaviour.

`top_k` selects how many results come back, from 1 to 50, and defaults to
`RERANK_TOP_K`. The ceiling is not arbitrary: stage 1 retrieves `RETRIEVAL_TOP_K`
candidates and stage 2 can only order what it was given, so a larger request is
rejected with a 422 rather than quietly returning fewer results than asked for.
The UI exposes 10 / 24 / 50 next to the result count.

`POST /api/search/image_url` makes the server fetch a URL you supply, so it resolves
the host first and refuses private, loopback, link-local and metadata addresses, caps
the download size, and accepts only `http`/`https`.

Every `/api` route except `/api/health` is rate limited per client IP; over the
budget the response is `429` with a `Retry-After` header. See Configuration.

## Configuration

`backend/.env` (see `.env.example`):

| Setting | Default | Notes |
|---|---|---|
| `CLIP_RETRIEVAL_MODEL` | `ViT-B/32` | must match the model that built the index |
| `CLIP_RERANK_MODEL` | `ViT-L/14` | only loaded if `images_vitl14` exists |
| `RETRIEVAL_TOP_K` | 50 | candidates pulled from ChromaDB |
| `RERANK_TOP_K` | 24 | results returned when a request omits `top_k` |
| `SKIP_RERANK_ON_CPU` | False | skip stage 2 entirely on CPU |
| `MAX_IMAGE_UPLOAD_MB` | 10 | rejected above this |
| `HEATMAP_CACHE_MAX_FILES` | 500 | on-disk LRU |
| `FRONTEND_DIST` | `frontend/dist` | if it holds an `index.html`, the SPA is served at `/` |
| `RATE_LIMIT_ENABLED` | True | per-IP token buckets, see below |
| `RATE_LIMIT_SEARCH_PER_MIN` | 60 | text search, stats, metrics |
| `RATE_LIMIT_HEAVY_PER_MIN` | 30 | heatmaps, uploads, URL fetches |
| `TRUST_FORWARDED_FOR` | False | set True **only** behind a proxy that rewrites the header |
| `TRUSTED_PROXY_HOPS` | 1 | how many proxies sit in front; `X-Forwarded-For` is read from the right by this many |

### Rate limiting

A public URL exposes two endpoints that cost real CPU — heatmap generation
(~335 ms uncached) and the server-side URL fetcher — so they get their own, much
smaller budget than text search. Over the limit is `429` with a `Retry-After`
header; `/api/health` is never limited, so liveness still answers while a client
is being throttled.

The buckets live in process memory, which is correct for a single-container
deployment and wrong for anything horizontally scaled. `TRUST_FORWARDED_FOR`
exists because behind a proxy every request shares one socket peer and the
forwarded header is the only thing separating clients — while with no proxy that
same header is caller-controlled and would defeat the limiter entirely.

When it is trusted, the header is read **from the right**, `TRUSTED_PROXY_HOPS`
entries in. Proxies append, so the leftmost entry is whatever the caller put
there; keying buckets on it hands every request a fresh budget and turns the
limiter off while appearing to work. Set the hop count to the number of proxies
actually in front of the process.

One honest limitation: clients behind a shared NAT are one key. On a public demo
that is the right trade — the alternative is no bound at all — but it means a
lecture hall on one network shares a budget.

## Tests

```powershell
pytest                  # everything
pytest -m "not slow"    # what CI runs, ~0.4 s
pytest -m slow          # loads real CLIP weights (~338 MB on first run)
```

The `slow` tests are the ones that matter for explainability: they assert that two
different queries produce two different heatmaps, and that the map is not the
degenerate fallback. Those are the assertions that would have caught the silent
failure described above, and CI cannot run them without downloading the weights.

CI runs the fast suite plus a frontend production build on every push.

## Layout

```
backend/
  app.py                  FastAPI routes, upload validation, SSRF guard, SPA mount
  search_engine.py        three-stage orchestration, heatmap cache, metrics
  config.py               pydantic-settings, reads backend/.env
  ratelimit.py            per-IP token buckets for the public deployment
  models/
    clip_encoder.py       CLIP wrapper, attention rollout, Grad-CAM
    cross_encoder.py      stage-2 re-scoring, optional ViT-L/14 mode
    attention_viz.py      heatmap rendering and overlay
frontend/src/             React 18 + Vite + Tailwind + TanStack Query
notebooks/                Colab indexing and evaluation
scripts/                  indexing, index maintenance, evaluation, figures, smoke test
tests/                    fast unit tests + slow model-backed tests
reports/                  supervisor reports, deploy evidence, measurement records
Dockerfile                three stages: npm build, pip venv, slim runtime
docker-compose.yml        the same image, locally, on :8000
```

## Roadmap

- Build the `images_vitl14` collection so stage 2 becomes a real reranker, and measure
  whether it actually improves on the 30.4 % / 65.9 % baseline above. Currently the only
  open question worth answering — stage 2 as it stands changes nothing.
- Scale from val2017 (5 k) to train2017 (118 k) and re-measure latency. Note that this
  breaks the current deployment shape: 118 k images do not belong baked into a
  container image, so the index would have to move to a mounted volume or object
  storage.

## Credits

CLIP by OpenAI. Dataset: [MS-COCO](https://cocodataset.org) 2017. Attention Rollout
follows Abnar & Zuidema (2020); the query-conditional map is Grad-CAM (Selvaraju et al.)
applied to the vision transformer.
