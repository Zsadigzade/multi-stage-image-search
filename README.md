# Multi-Stage Image Search

Search 5 000 MS-COCO photos by typing a description, then ask the model why it
picked any result and get a saliency map over that image. It also takes a photo or
an image link as the query instead of text.

CLIP embeddings in ChromaDB answer text queries, DINOv2 answers image ones, exact
cosine re-scores the candidates, and a query-conditional saliency map draws the
explanation. It runs on a laptop with no GPU, and a text query takes about 80 ms.

![Search results](media/results-page.png)

**The technical account is [reports/TECHNICAL_REFERENCE.md](reports/TECHNICAL_REFERENCE.md)** —
how each stage works, every measurement with the file behind it, what the system
deliberately does not do, and answers to the questions this design invites. This
file is how to run it.

---

## For the course coordinator

**Double-click `RUN_ME.bat`.** That is the whole procedure.

It checks the machine, sets up a private virtual environment inside the project
folder, installs what it needs, starts the server, waits until it is genuinely
answering, and opens your browser at **<http://localhost:8000>**.

You need **Python 3.10 or newer** and about 1.5 GB of free disk. Nothing else — no
Node, no GPU, no Colab account, no Docker, no cloud account. If Python is missing,
the launcher says so and links the installer rather than failing with a stack
trace.

**The first run takes several minutes** and needs an internet connection: it
downloads PyTorch, then CLIP (338 MB) and DINOv2 (330 MB). The window prints
`Loading CLIP ViT-B/32` while it works — it has not frozen. **Every run after that
starts in about five seconds**, offline. If a download is interrupted, run it
again; nothing already fetched is re-downloaded.

The launcher refuses to start on a problem rather than starting into a broken
state, so if it opens your browser, the system behind it is working. It checks
Python's version, that the index is present *and* non-empty, that port 8000 is
free, and that the server really answers `/api/health`. Each refusal prints what to
do about it.

<details>
<summary>Prefer Docker, or not on Windows?</summary>

```bash
docker compose up --build          # then open http://localhost:8000
```

On macOS or Linux without Docker:

```bash
python -m venv backend/.venv
backend/.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
backend/.venv/bin/pip install -r backend/requirements.txt
cd backend && .venv/bin/uvicorn app:app --port 8000
```

</details>

### A five-minute tour

Each step exercises a different part of the pipeline. The expected results are from
a real run, so you can tell working from broken.

**1. Text search.** Type `a red double decker bus`. A grid of buses comes back
within a second, the top result scoring about `0.33`. Search fires when you ask for
it, on Enter or the search button, never while you are still typing.

**2. The pipeline strip.** Above the results, three numbers: stage 1 retrieval,
stage 2 re-scoring, and the total. Stage 2 reads a fraction of a millisecond
against tens for stage 1, and the line below counts what it actually did to this
page — normally *"Stage 2 reordered 0 of 24 results"*. **Stage 2 is a correctness
pass, not a second model**, and the interface says so per search rather than
asserting it once.

Two pickers sit there. **Show** (10 / 24 / 50) is how many results to display.
**Pool** (50 / 100 / 200) is how many candidates stage 1 retrieves, which is the
ceiling on everything after it. Widening is worth doing: measured with exact
search, recall@50 is 89.4 % and recall@100 is 96.0 %, so 50 → 100 recovers 6.6
points of reachable ceiling for about 3 ms. The default stays at 50 because that is
what every published number was measured at. Ask for more results than the pool
holds and the API refuses with a 422 rather than silently truncating.

**3. Break a compound query apart.** Type `a dog on a couch` and a *"search each
term on its own"* button appears. It runs `dog` and `couch` separately and outlines
any image that came back for both. Usually none do, and that is the point: P@10 is
86.3 % on single nouns and **15.1 % on pairs**, because CLIP turns the whole query
into one vector and lands between the two concepts rather than at their
intersection.

**4. The saliency map — the part worth your attention.** Click any result.

*For a text query*, the overlay shows which patches drove the match, and **the
claim to test is that it depends on your query, not only on the image.** Run two
queries that both return the same photo — `a red double decker bus` and `a bus on a
city street` — then compare that photo's map under each. The overlay shifts.

*For an image query* — an upload, a link, or *find similar* — the map is computed
by **DINOv2, the model that actually ranked the result**, against your query image.
Two different query photos produce two different maps of the same result.

Both maps report their own measured localisation, with the control, under the
image. **Never read a hit rate without its control**: 17.5 % is 11× chance and
80.5 % is 1.6×, so read apart, the ordering inverts.

**5. Ask it for something it cannot do.** Search `a person welding metal`. You still
get a full page of twenty-four results, because the ranking is always relative — there is no threshold below
which it returns nothing, and no image in the corpus depicts welding. This is the
corpus's domain showing, not the ranker failing; the score band under the results is
what tells you the top score sits where a weak match sits.

### What was measured

Every figure below has a document behind it in `reports/metrics/`.

| | |
|---|---|
| Captions, 5 000 queries | R@1 **30.4 %**, R@10 65.9 %, MRR 0.4210 |
| Phrases, single noun | P@10 **86.3 %** |
| Phrases, two terms | P@10 **15.1 %** — the real workload, and the real limit |
| Image queries, DINOv2 vs CLIP | P@10 **80.9 %** vs 72.2 %, +8.7 pp CI [+6.6, +10.8] |
| Corpus scope | the 80 categories are a median **1.56 %** of images each, every other caption word **0.04 %** |
| Text saliency, pointing game | small 17.5 % / medium 59.0 % / large 80.5 % |
| | against controls of 1.5 % / 10.8 % / 50.4 % |
| Image saliency, pointing game | small 25.0 % / medium 49.0 % / large 81.5 % |
| | +27.5 pp CI [+23.2, +31.8] over what it replaced |

The caption figures land within a point of published zero-shot CLIP ViT-B/32 COCO
5k results, which **is** the evidence the pipeline is wired correctly: a subtle bug
lands far below its baseline, not slightly beside it.

The two saliency rows are **not comparable to each other** — one points with a
word, the other with a picture. See
[reports/metrics/dino-saliency.md](reports/metrics/dino-saliency.md).

**Both figures score one patch of the map, and four separate defects have sat
between a correct map and the picture a reader sees** — a gate that scored the
sharpest map a grid can hold at exactly chance, a display floor that collapsed on
one of the two families, an opacity ramp that drew a correct map as nothing, and a
rainbow colormap. All four are measured and fixed in
[reports/metrics/overlay-rendering.md](reports/metrics/overlay-rendering.md); none of
them can move a number above, because every transform is monotone and the metric
scores the argmax.

**The corpus is closed-domain, and that is a property rather than a defect.** COCO's
images were collected by searching for its 80 categories, so those categories are
1–6 % of the corpus each and everything else falls off a cliff — 83 % of the words in
COCO's own captions describe fewer than 10 of the 5 000 images. Ask for something
outside that domain, like *a person welding metal*, and you get the ten nearest
photographs rather than nothing, because the score cannot separate a weak query from
an out-of-domain one. Scaling does not fix it: train2017 is 24× larger and holds two
images mentioning welding. [reports/metrics/corpus-scope.md](reports/metrics/corpus-scope.md).

---

## Running it for development

```powershell
# terminal 1 - the API on :8000
cd backend
.venv\Scripts\uvicorn.exe app:app --reload --port 8000

# terminal 2 - Vite on :5173
cd frontend
npm install
npm run dev
```

Then open <http://localhost:5173>. Vite forwards `/api` and `/media` to the
backend, so one address is enough.

`RUN_ME.bat` serves the **built** bundle in `frontend/dist`, so after changing
anything under `frontend/src` you need `npm run build` for that path to show your
work.

Needs Python 3.10+, Node 18+, about 1 GB of disk. No GPU — every number in this
project was measured on a CPU.

## Get an index first

Searching does nothing until there are images in the database. **Nothing errors
when the index is missing** — the server starts, the page loads, and results come
back empty — so check rather than trusting the screen:

```powershell
curl http://localhost:8000/api/health      # {"status":"ok","indexed_images":5000}
```

`5000` means you are ready. `0` means a code-only clone, which is the normal state
after `git clone`: `data/` is gitignored. Three ways to fill it.

**It came with the folder.** If someone handed you a copy rather than a clone,
`data/chroma_db/` and `data/thumbnails/` may already be there.

**Build the COCO index.** Run `notebooks/01_colab_index_coco.ipynb` on Colab with a
T4. About 20 minutes for val2017; it writes a `chroma_db` and a `thumbnails` folder
to your Drive. Download both into `data/`. For image queries you also need
`scripts/index_dinov2.py`, which builds the second collection.

**Index your own photos.** Put them in `data/images/` and run:

```powershell
python scripts/index_images.py
python scripts/index_images.py --images C:\path\to\photos
```

Much slower without a GPU, which is why COCO goes through Colab.

`data/images/` is empty on purpose. The 5 000 files that used to be there were
exact copies of the thumbnails — 67 MB for nothing.

Point `IMAGES_DIR` at your full size originals and the overlay is **drawn** on them
instead of on the 256 px thumbnail, which is the difference between a blocky
explanation and a sharp one:

```ini
# .env
IMAGES_DIR=data/val2017
```

The saliency **map** is still computed from the thumbnail, on purpose. Every
localisation figure this project publishes was measured at that resolution, and a map
computed from the original is a different map with no measurement behind it. The two
paths are `get_image_path` (the map) and `get_render_path` (the drawing). If the two
files disagree in aspect ratio by more than 0.01 the original is refused and the
thumbnail is drawn on, because the patch grid is laid over the canvas's own crop box
and a grid over the wrong shape is the misregistration this project has already paid
for once.

## Troubleshooting

**An empty page, or "no images indexed yet".** The index is missing. Check
`data/chroma_db/` exists and `/api/health` reports more than 0. See above.

**First start hangs.** It is downloading model weights. Watch the terminal.

**Image queries return 503.** The DINOv2 collection is missing or does not match
the image count. The response names which check failed. There is no CLIP fallback
on purpose: answering from a different model under DINOv2's name would serve a
ranking measured at 72.2 % as though it were the one measured at 80.9 %.

**Port 8000 in use.** Usually an old backend still running. Close it, or start
somewhere else: `RUN_ME.bat -Port 8100`, or set the `PORT` environment variable.

Setting `PORT` in `backend/.env` does **not** move it. Nothing reads `settings.PORT`:
the container takes `PORT` from the environment in its `CMD`, and the launcher used
its own literal `8000` until 2026-09-07, so that instruction was inert.

**Broken images in the results.** `data/thumbnails/` is missing or does not match
the index. Both have to come from the same indexing run.

**429 Too Many Requests.** The rate limiter is working. Wait the seconds in
`Retry-After`.

**Backend changes do not show up.** Restart it. A `--reload` server can keep
serving old code and will not tell you.

## Configuration

`backend/.env`, see `.env.example`:

| Setting | Default | Notes |
|---|---|---|
| `CLIP_RETRIEVAL_MODEL` | `ViT-B/32` | must match the model that built the index |
| `CLIP_RERANK_MODEL` | `ViT-L/14` | only loaded if `images_vitl14` exists |
| `DINOV2_MODEL` | `facebook/dinov2-base` | answers image queries and their saliency |
| `DINOV2_COLLECTION_NAME` | `images_dinov2_b14` | missing or short means image paths 503 |
| `RETRIEVAL_TOP_K` | 50 | default candidate pool |
| `RERANK_TOP_K` | 24 | results returned when a request omits `top_k` |
| `MAX_IMAGE_UPLOAD_MB` | 10 | bigger uploads are refused |
| `HEATMAP_CACHE_MAX_FILES` | 500 | oldest cached maps are deleted |
| `FRONTEND_DIST` | `frontend/dist` | with an `index.html` there, the app is served at `/` |
| `RATE_LIMIT_SEARCH_PER_MIN` | 60 | text search, stats, metrics |
| `RATE_LIMIT_HEAVY_PER_MIN` | 30 | saliency maps, uploads, URL fetches |
| `TRUST_FORWARDED_FOR` | False | only True behind a proxy that rewrites the header |

**Rate limiting.** Making a map and fetching a URL cost real CPU, so they get a
smaller budget than text search. `/api/health` is never limited, so the health
check still answers while a client is blocked. The buckets live in this process's
memory, which is right for one container and wrong for anything scaled out.
`TRUST_FORWARDED_FOR` exists because behind a proxy every request arrives from the
same socket; with no proxy that header is whatever the caller typed and would
defeat the limiter entirely. When trusted it is read **from the right**,
`TRUSTED_PROXY_HOPS` entries in. Everyone behind one NAT counts as one client — the
right trade for a public demo, but a lecture hall shares a budget.

## Tests

```powershell
pytest                                # 302 (277 fast + 25 slow)
pytest -m "not slow"                  # the fast suite, a few seconds
pytest -m slow                        # loads the real model weights
cd frontend; npx vitest --run         # 106
ruff check .
```

The `slow` tests are the important ones. They check that two different queries give
two different maps and that the map is not the degenerate fallback. **No CI can run
them** without downloading 668 MB of weights, so run them locally before touching
anything under `backend/models/`.

`.gitlab-ci.yml` runs the fast suite, `ruff check`, `ruff format --check` and a
frontend build on every push. It is the only pipeline.

**A refactor is proved by an empty `git diff`.** These rewrite their committed
artifacts byte-for-byte, so any change to a published number shows up as a diff:

```powershell
python scripts/evaluate_heatmap.py --arm 2
python scripts/evaluate_dino_saliency.py --arm b
python scripts/evaluate_image_search.py --space dinov2
python scripts/measure_corpus_scope.py
```

The overlay's own constants are measured too, and re-derived rather than asserted:

```powershell
python scripts/calibrate_informative.py --n 400   # the threshold that refuses a map
python scripts/measure_saliency_coverage.py       # the floor, against the COCO boxes
python scripts/measure_overlay_visibility.py      # the share a reader can see
python scripts/calibrate_overlay_legibility.py    # the ink the frame is allowed
python scripts/calibrate_display_floor.py         # superseded; keeps the 2026-08 number
```

Full command list in
[reports/TECHNICAL_REFERENCE.md](reports/TECHNICAL_REFERENCE.md) §15.

## Layout

```
backend/
  app.py               FastAPI entry point
  routes/              search, images, system
  search_engine.py     the three-stage pipeline
  heatmap_service.py   picks which model explains a result, and caches it
  image_index.py       ChromaDB collections
  query_refs.py        keeps a query image alive from search to explanation
  models/
    clip_encoder.py    text and image embeddings, query-conditional saliency
    dino_encoder.py    image embeddings and patch-similarity saliency
    attention_viz.py   crop geometry, overlay rendering, informativeness
frontend/src/          React 18 + Vite + Tailwind + TanStack Query
scripts/               indexing, evaluation, deployment checks
notebooks/             Colab indexing and evaluation
reports/               the technical reference, protocols, and every measurement
```

`scripts/smoke_deploy.py <url>` is the gate for claiming a deployment works: it
runs over HTTP from outside and checks the index, the SPA not shadowing `/api`,
image URLs resolving to real bytes, `top_k` honoured and its ceiling refused, the
rate limiter, and that two queries produce two different maps for one image.

## Credits

MS-COCO 2017 (CC BY 4.0) · OpenAI CLIP (MIT) · DINOv2 (Apache-2.0) · ChromaDB ·
FastAPI · React. Coursework for NPRG045.
