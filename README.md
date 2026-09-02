# Multi-Stage Image Search

Search 5000 MS-COCO photos by typing a description, then ask the model why it
picked any result and get a heatmap over that image. It also takes a photo or an
image link as the query instead of text.

CLIP embeddings in ChromaDB answer text queries, DINOv2 answers image ones, exact
cosine re-scores the candidates, and a query-conditional saliency map over the
vision transformer draws the explanation. It runs on a laptop with no GPU, and a
text query takes about 40 ms.

![Search results](media/results-page.png)

---

## For the course coordinator

Start here if you are assessing this project. Two paths follow: **run it** (about
five minutes of your time, plus one download), then **read it** (a map of which
file does what, and what the measurements do and do not support).

For the technical account in one place — how each stage works, every measurement
with the file behind it, what the system deliberately does *not* do, and answers
to the questions this design invites — see
**[reports/TECHNICAL_REFERENCE.md](reports/TECHNICAL_REFERENCE.md)**.

### Run it

**Double-click `RUN_ME.bat`.** That is the whole procedure.

It checks the machine, sets up a private virtual environment inside the project
folder, installs what it needs, starts the server, waits until it is genuinely
answering, and opens your browser at **<http://localhost:8000>**.

You need **Python 3.10 or newer** and about 1.5 GB of free disk. Nothing else —
no Node, no GPU, no Colab account, no Docker, no cloud account. If Python is
missing, the launcher says so and links the installer rather than failing with a
stack trace.

**The first run takes several minutes** and needs an internet connection: it
downloads PyTorch and then the CLIP model (338 MB). The window prints
`Loading CLIP ViT-B/32` while it works — it has not frozen. **Every run after
that starts in about five seconds**, offline. If a download is interrupted, just
run it again; nothing already fetched is re-downloaded.

To stop the server, close the window or press Ctrl+C.

The launcher refuses to start on a problem rather than starting into a broken
state, so if it does open your browser, the system behind it is working. It
checks Python's version, that the search index is present *and* non-empty, that
port 8000 is free, and that the server really answers `/api/health` before
opening anything. Each refusal prints what to do about it.

<details>
<summary>Prefer Docker, or not on Windows?</summary>

`RUN_ME.bat` is Windows. The container is the same application on the same port
and needs neither Python nor Node:

```bash
docker compose up --build          # then open http://localhost:8000
```

On macOS or Linux without Docker, run the steps by hand:

```bash
python -m venv backend/.venv
backend/.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
backend/.venv/bin/pip install -r backend/requirements.txt
cd backend && .venv/bin/uvicorn app:app --port 8000
```

</details>

### A five-minute tour

Each step exercises a different part of the pipeline. Expected results are from a
real run, so you can tell working from broken.

**1. Text search.** Type `a red double decker bus`. You should get a grid of buses
within a second, the top result scoring about `0.33`. Try `a plate of pizza on a
table` and `a man riding a skateboard` — same behaviour, different photos. Search
fires when you ask for it, on Enter or the search button, and never while you are
still typing.

**2. The pipeline panel — where the project's claim is visible.** After the first
search, a three-part strip appears above the results showing what each stage cost:
*Stage 1 retrieval* (CLIP over 50 candidates), *Stage 2 re-scoring*, and the total.
Stage 2 will read a fraction of a millisecond against tens for stage 1. That gap is
the honest picture of what stage 2 is — a cheap correctness pass, not a second
model. Below it, a line states what stage 2 actually did to this page — normally
*"Stage 2 reordered 0 of 10 results"*, which is the claim above, counted rather
than asserted.

The strip also holds two pickers. **Results** (10 / 24 / 50) is how many to show.
**Pool** (50 / 100 / 200) is how many candidates stage 1 retrieves, and it is the
ceiling on everything after it — stage 2 can only reorder what stage 1 fetched.
Widening is worth doing: measured with exact search, recall@50 is 89.4 % and
recall@100 96.0 %, so 50 → 100 recovers 6.6 points of reachable ceiling for about
3 ms. The default stays at 50 because that is what every number in this README was
measured at. Ask for more results than the pool holds and the API refuses with a
422 rather than silently truncating.

**2b. Break a compound query apart.** Type something like `a dog on a couch` and a
*"search each term on its own"* button appears. Pressing it runs `dog` and `couch`
separately and outlines any image that came back for both. Usually none do, and
that is the point: P@10 is 86.3 % on single nouns and 15.1 % on pairs, because CLIP
turns the whole query into one vector and lands between the two concepts instead of
at their intersection. It runs only when asked, since each term costs a full search.

**3. Heatmap — the part worth your attention.** Click a result. A red-and-blue
overlay shows which patches of the image drove the match, red where the model
looked. It appears only for text searches, because an upload or a similar-search
has no words to explain.

**The claim to test is that the map depends on your query, not only on the
image.** Run two queries that both return the same photo — `a red double decker
bus` and `a bus on a city street` work — then open that photo's heatmap under
each and compare. The overlay shifts. `media/heatmap_examples.png` is the
controlled side-by-side if a pair does not overlap; effect size varies honestly,
obvious on the bus and cat rows and subtle on the dog row. The automated version
of this check byte-compares two queries against one image and is what
`scripts/smoke_deploy.py` runs.

This matters because the feature was once broken in a way nothing caught: it drew
a convincing picture while ignoring the query entirely, and a plausible-looking
overlay was accepted as evidence for months. The first heatmap on an image takes
around half a second; after that it is cached and returns instantly.

**The map is now scored, not only compared.** A pointing game over 1200 COCO
objects asks how often the hottest patch lands inside a ground-truth box of the
queried category, against the chance of a random point doing the same: **17.5% on
small objects against a 1.5% control, 59.0% against 10.8% on medium, 80.5% against
50.4% on large.** Both numbers matter — 17.5% is eleven times chance and 80.5% is
1.6 times chance, so quoting either without its control inverts the ranking. The
app shows them under every overlay. Method and full result in
[reports/metrics/heatmap-localisation.md](reports/metrics/heatmap-localisation.md).

That measurement found the real defect. The overlay was **misregistered**: CLIP
crops a centre square, so the 7x7 grid described that crop while the code stretched
it over the whole image — 92 px of displacement on a 640x426 photo, and none at all
on a square one, which is why only some results looked wrong. Fixing the mapping
alone was worth **+7.8 points, 95% CI [+5.3, +10.5]**. The overlay now covers only
the crop, and the bands outside it are dimmed because the model never received them.

**4. Image search.** Upload any photo, or paste a link ending in `.jpg`/`.png`.
Pasting a link switches the app into image mode and says so under the box.
Uploaded images are used **only as a query** and never enter the index — an index
that grew when someone searched would invalidate every accuracy number in the
report.

**This path is answered by a different model.** Image queries go to DINOv2
ViT-B/14, not CLIP, because it was measured 8.7 points of P@10 better at the job
(80.9% against 72.2%, 95% CI [+6.6, +10.8], both against the same 3.9% random
control). The rule that decided it was written down before the first DINOv2
vector existed. DINOv2 has no text encoder, so text search and the heatmap are
untouched by it. `/api/stats` names both models.

**There is no CLIP fallback on this path.** If the DINOv2 collection is missing,
or holds a different number of vectors than there are images, the image endpoints
answer **503** and say which of the two it was; text search and heatmaps go on
working. Falling back to CLIP would serve a ranking measured at 72.2% while
`/api/stats` still named DINOv2, so the refusal is the honest option. The reason
is reported as `image_query_reason`, and `image_query_space` is `null`.

The score on an image result is therefore not the same quantity as the score on
a text result, and the results page says which space it came from. Two unrelated
COCO photos score 0.467 against each other in CLIP's image space and 0.013 in
DINOv2's.

**5. Find similar.** Every result card has a button for it. This is the fastest
path in the app because the embedding is already stored, so no model runs at all.
The query image itself is excluded from its own results.

**6. See the live numbers.** Open <http://localhost:8000/api/metrics>. It reports
p50 and p95 per stage from the requests *you just made*, and separates retrieval
from re-scoring. <http://localhost:8000/api/stats> reports which model is actually
loaded. Both read runtime state, not configuration — `rerank_model: null` there is
correct and honest, not a defect (see below).

API docs, if you want to poke the endpoints directly:
<http://localhost:8000/docs>.

### Read it

Suggested reading order, shortest path to understanding the system:

| # | File | Lines | What to look for |
|---|---|---|---|
| 1 | `backend/search_engine.py` | 316 | The three stages end to end. Start at `search_text()` — retrieve 50, re-score, return. This is the spine of the project. |
| 2 | `backend/models/clip_encoder.py` | 248 | The ML. `get_query_conditional_attention()` is the Grad-CAM that makes heatmaps query-dependent; `get_image_attention()` is Attention Rollout (Abnar & Zuidema, 2020) used when there is no query. |
| 3 | `backend/models/cross_encoder.py` | 88 | Stage 2, and the honest account of what it is. |
| 4 | `backend/routes/` + `backend/app.py` | 273 | The HTTP surface: three routers, upload limits, and the SSRF guard on the fetch-by-URL endpoint. `app.py` itself only wires them together. |
| 5 | `backend/image_index.py` | 114 | Every ChromaDB call in one place, including the guard that refuses a half-built DINOv2 collection. |
| 6 | `backend/models/attention_viz.py` | 158 | How patch scores become the coloured overlay. |
| 7 | `frontend/src/hooks/useImageSearch.js` + `lib/search.js` | 289 | The UI's search-mode state machine and query helpers, deliberately kept out of the components so they can be tested. |

`scripts/` holds the evaluation and verification tooling; there is a table of every
script under [Scripts](#scripts). `reports/SUPERVISOR_REPORT_STAGE2.md` is the
written report, and every number in it traces to a command stored under `reports/`.

**What the measurements do not support.** These are stated here rather than left
for you to find:

- **Stage 2 is a correctness pass, not a reranker.** Over 5000 caption queries it
  changed the top 10 for *one*, and over 318 phrase queries for *none*. It
  re-scores with exact cosine in the same embedding space as stage 1, so it can
  only fix near-ties the approximate index got wrong. It is kept because it costs
  0.3 ms and becomes load-bearing as the index grows. It is never described as
  improving accuracy, because it does not.
- **A real ViT-L/14 reranker is wired but has never been run.** The code path
  exists and activates only if a second collection of 768-D embeddings is built.
  Until then the larger model is not loaded, which is why `/api/stats` reports
  `rerank_model: null`. The acceptance rule for that experiment was committed
  *before* any result existed (`ab4c677`), so it cannot be adjusted afterwards.
- **Two-word queries are the real weakness.** P@10 is 86.3% on single nouns and
  **15.1%** on pairs like `dog and couch`. The model does not compose terms well,
  and this is reported per stratum rather than pooled, because a pooled average
  would hide it.
- **Recall@50 of 89.0% is a ceiling of the candidate pool, not of the model.**
  Stage 1 fetches 50 candidates, so no re-ranking over *that pool* can exceed it
  while R@1 sits at 30.4%: 58.6 points of headroom. The pool size is a config
  value, though, so the ceiling moves when it does — measured with exact search,
  R@100 is 96.0% and R@200 98.7%.

Accuracy tables, how to reproduce each number, and the reasoning behind them are
in [Accuracy](#accuracy). Everything above was measured on CPU.

---

## What you need

- Python 3.10 or newer
- Node 18 or newer
- About 1 GB of disk for the CLIP weights and the index
- No GPU. Everything in this README was measured on a CPU

## Install and run

**Just want to use it?** Double-click `RUN_ME.bat`. It needs only Python 3.10+,
checks everything first, starts the server and opens the browser at
<http://localhost:8000>. No Node, because the backend serves the committed React
build itself. Details in [For the course coordinator](#for-the-course-coordinator).

**Working on the frontend?** Run the dev server instead, so edits hot-reload.
Run `RUN_ME.bat` once first — it makes the virtual environment and writes
`backend/.env` — then start the two processes in two terminals:

```powershell
# terminal 1 - the API on :8000
cd backend
.venv\Scripts\uvicorn.exe app:app --reload --port 8000

# terminal 2 - Vite on :5173
cd frontend
npm install
npm run dev
```

Then open <http://localhost:5173>.

The backend listens on port 8000 and Vite forwards `/api` and `/media` to it, so
you only need the one address. Note that `RUN_ME.bat` serves the *built* bundle in
`frontend/dist`, so after changing anything under `frontend/src` you need
`npm run build` for that path to show your work.

The CLIP weights (338 MB) download the first time the backend starts, so the first
run takes a few minutes longer than the ones after it.

To run it in Docker instead, which is how it deploys, everything is served on one
port:

```powershell
docker compose up --build     # then open http://localhost:8000
```

## Get an index first

Searching does nothing until there are images in the database. Nothing errors when
the index is missing — the server starts, the page loads, and results come back
empty — so check `/api/health` rather than trusting the screen.

Three ways to get one.

**It came with the repository.** `data/chroma_db/` (15 MB) and `data/thumbnails/`
(79 MB) are both gitignored, so a plain clone does *not* carry them and every search
returns nothing until you supply them. If someone handed you a copy of the folder
rather than a clone, they may already be there. Check rather than assume:

```powershell
curl http://localhost:8000/api/health      # {"status":"ok","indexed_images":5000}
```

`5000` means you are ready. `0` means you have a code-only clone — `data/` is
gitignored, so this is the normal state after `git clone` — so use one of the two
options below, or ask for the index archive and unzip it into `data/`.

**Use the COCO index.** Run `notebooks/01_colab_index_coco.ipynb` on Google Colab
with a T4 GPU. It takes about 20 minutes for val2017 and saves a `chroma_db`
folder and a `thumbnails` folder to your Google Drive. Download both and put them
in `data/`, so you end up with `data/chroma_db/` and `data/thumbnails/`.

**Index your own photos.** Put them in `data/images/` and run:

```powershell
python scripts/index_images.py
python scripts/index_images.py --images C:\path\to\photos    # or another folder
```

This is much slower without a GPU, which is why COCO goes through Colab.

Check it worked:

```powershell
curl http://localhost:8000/api/health      # {"status":"ok","indexed_images":5000}
```

`data/images/` is empty on purpose in the normal setup. The 5000 files that used
to be there were exact copies of the thumbnails, so they were 67 MB for nothing.
The folder itself has to stay, because the path lookup checks it first and then
falls back to the thumbnail. If you do have full size originals, put them there
and the heatmaps are computed on those instead.

## How to use it

**Text search.** Type a description, for example "a red double decker bus", and
the 5000 images are ranked by how well they match. Results come back as you stop
typing.

**Image search.** Upload a photo, or paste a link that ends in `.jpg`, `.png` or
similar. Pasting such a link switches the app into image mode and says so under
the box, so you can switch it back if you meant to search for the text.

**Find similar.** Every result has a button to find images like that one. This is
the fastest search in the app, because the embedding is already stored and nothing
has to be encoded.

**Heatmap.** Click a result to see which parts of the image made it match. The
overlay is red where the model looked and blue where it did not. It only appears
for text searches, because an upload has no words to explain.

**Result count.** The picker at the top switches between 10, 24 and 50 results.
50 is the maximum, because stage 1 only ever fetches 50 candidates.

## Troubleshooting

**"No images indexed yet" or an empty page.** The index is missing. Check
`data/chroma_db/` exists and `curl http://localhost:8000/api/health` reports more
than 0 images. See "Get an index first".

**First start hangs for a long time.** It is downloading the CLIP weights, 338 MB.
Watch the terminal, it prints "Loading CLIP ViT-B/32".

**Port 8000 or 5173 already in use.** Something else is running, often an old
backend from a previous session. Close it, or change `PORT` in `backend/.env`.

**Images are broken in the results.** `data/thumbnails/` is missing or does not
match the index. The two have to come from the same Colab run.

**429 Too Many Requests.** The rate limiter is doing its job. Wait the number of
seconds in the `Retry-After` header. See Configuration if you want to raise it.

**The heatmap button does nothing.** It is disabled for uploads, image links and
similar searches, because there is no text query to explain.

**Changes to the backend do not show up.** Restart it. A `--reload` server can
keep serving the old code, and it will not tell you.

## How it works

![Architecture](reports/architecture.svg)

The whole stack in one picture — browser to ChromaDB, plus the offline indexing
and evaluation that never run inside the app. `reports/architecture.drawio` is the
editable source; `reports/architecture.svg` is regenerated by
`python scripts/render_architecture.py`.

```
query -> Stage 1: retrieval        text  -> CLIP ViT-B/32   -> images
         5000 images to top 50     image -> DINOv2 ViT-B/14 -> images_dinov2_b14
                                   ChromaDB (HNSW, cosine)              ~40 ms
             |
             v
         Stage 2: re-scoring       exact cosine over those same candidates
         top 50 to top 10                                               <1 ms
             |
             v
         Stage 3: explanation      saliency on the ViT, only when asked
         one image to a heatmap                                 ~335 ms, 9 ms cached
```

**Stage 1** encodes the query once and gives it to ChromaDB, which searches 5000
image embeddings that were computed ahead of time. So a normal text search runs
no image inference at all.

**Text and image queries are answered by different models, in different spaces.**
Text goes to CLIP ViT-B/32, because it is the only one of the two with a text
encoder at all. An uploaded photo, an image URL or "find similar" goes to DINOv2
ViT-B/14, which beat CLIP on that task by **8.7 points of P@10, 95% CI
[+6.6, +10.8]**, measured under a rule fixed before the first DINOv2 vector
existed — see [reports/metrics/dinov2-image-search.md](reports/metrics/dinov2-image-search.md).
DINOv2 has no text tower, so it changes nothing about text search or the
heatmap, and `/api/stats` reports the two models separately.

The two scores are not comparable quantities. Two unrelated COCO photos score
0.467 against each other in CLIP's image space and 0.013 in DINOv2's, so the
same number means different things depending on which one produced it. The
results page names the space and its measured range rather than showing a bare
number.

**Stage 2 is a correctness pass, not a stronger model, and at this size it does
almost nothing.** ChromaDB's HNSW index is approximate, so this stage scores the
same candidates again with exact cosine in the same ViT-B/32 space, which can fix
near-ties the index got in the wrong order. Over 5000 queries it changed the top
10 for 1 of them and moved no metric at all. At 5000 images HNSW is already
returning the exact order. It stays because it costs 0.2 ms, since it reuses the
query vector from stage 1, and because it starts to matter as the index grows.

A real reranker is wired up but off. If a ChromaDB collection called
`images_vitl14` exists, stage 2 switches to scoring against 768-D ViT-L/14
embeddings and loads that model. Building the collection means re-indexing
everything with ViT-L/14 in Colab. Until then the model is not loaded, because
600 MB with nothing to compare against is just wasted RAM.

**Stage 3** backpropagates the image-text similarity into a middle transformer
block and scores each patch by gradient times activation.

## Explainability

The same image with two different queries. The map moves:

![Query-conditional heatmaps](media/heatmap_examples.png)

Left is the image, middle is the heatmap for the query that found it, right is the
heatmap for an unrelated query as a control. Regenerate them with:

```powershell
python scripts/generate_heatmap_examples.py
```

Two details here are easy to get wrong, and both went wrong in this project first:

- **A normal hook on CLIP's attention captures nothing.**
  `ResidualAttentionBlock.attention()` calls `nn.MultiheadAttention` with
  `need_weights=False`, so it returns `(output, None)` and a forward hook sees no
  weights. Reading the attention means wrapping `attn.forward` to turn
  `need_weights` back on. Without that the code quietly falls back to something
  else and still returns a picture that looks convincing, which is exactly what
  happened here until it was tested instead of eyeballed.
- **The saliency has to read a middle block.** `VisionTransformer.forward` keeps
  only the CLS token, so in the last block the patch tokens feed nothing and their
  gradient is exactly zero, which gives a blank map. This reads at 75% of the
  depth. The last two blocks gave empty or inverted maps.
- **It is gradient x activation, and it is named that.** Channel-weighted Grad-CAM
  proper — the published method — was implemented and measured against it on the
  same 1200 objects under a rule fixed beforehand. It won nothing: +0.8 points,
  CI [-3.5, +5.2], spanning zero. So `/api/stats` reports
  `"method": "gradient x activation"`, because naming a method is a claim about
  what ran.

**Limits.** ViT-B/32 uses a 7x7 patch grid, so a heatmap is 49 numbers over a
224x224 crop. One patch already covers 2% of the image, which is why small objects
score 17.5% and will not improve without a finer grid — ViT-B/16 would give 14x14,
a different model and a different index. It explains the retrieval model, not
stage 2. **If the query matches nothing in the image, no overlay is drawn and the
API says so**: a map with nothing positive in it used to be normalised into a
confident, inverted picture.

There is also a query-agnostic map through Attention Rollout
(`get_image_attention`), used when no query is given.

## Speed

5000 COCO val2017 images, CPU only, median of 10 queries after a warm-up:

| Stage | Time |
|---|---|
| Retrieval (encode + search) | 39.6 ms |
| Re-scoring | 0.2 ms |
| **Total text search** | **39.9 ms** |
| Heatmap, first time | ~335 ms |
| Heatmap, cached | ~9 ms |
| Startup (load model + open database) | 2.3 s |

`/api/metrics` shows live numbers while the server runs.

Asking for more results does not change this. Stage 1 always fetches
`RETRIEVAL_TOP_K` candidates no matter how many results are wanted, so returning
50 instead of 10 costs +0.5 ms. That was measured interleaved, 30 queries per
condition, because running one condition after the other showed a +18.7 ms
difference that was entirely drift.

Inside Docker on this Windows machine the same queries take about 77 ms instead of
40 ms. A later measurement with the runs interleaved and shuffled put the paired
difference at -2.8 ms with a 95% interval of [-14.2, +8.6], so the container costs
nothing measurable and the gap above is the machine, not the container.

## Accuracy

Text to image over all 5000 indexed images. One random COCO caption per image is
used as the query, and the metric is where that image ends up:

| Metric | Stage 1 | + Stage 2 |
|---|---|---|
| Recall@1 | 30.4 % | 30.4 % |
| Recall@5 | 55.0 % | 55.0 % |
| Recall@10 | 65.9 % | 65.9 % |
| Recall@50 | 89.0 % | 89.0 % |
| MRR | 0.421 | 0.421 |

5000 queries, seed 42, over a 50-candidate pool, where a miss scores 0. Reproduce:

```powershell
python scripts/evaluate_retrieval.py --n 0
```

Three things to read off this table.

**The numbers are where they should be.** Zero-shot CLIP ViT-B/32 on COCO 5k text
to image is published at roughly 30% R@1 and 66% R@10, and this index is within
about a point of that. That is the real evidence the pipeline is wired correctly:
a bug in an embedding pipeline, like wrong normalisation or mismatched
preprocessing, usually lands far below the published baseline, not slightly off it.

**Recall@50 is the ceiling for stage 2 over a 50-candidate pool.** Stage 1 fetches
50 candidates and any stage 2 can only reorder them, so 89.0% is the best a reranker
could reach *without widening the pool*, while R@1 sits at 30.4%. That 58.6 point gap
is why a stronger stage 2 is worth building, and checking it cost one line. The bound
belongs to the pool rather than to the model: measured across the range with exact
search, R@100 is 96.0% and R@200 98.7%, so widening 50 → 100 buys 6.6 points of
ceiling for a few milliseconds. See `reports/TECHNICAL_REFERENCE.md` §9.

**Stage 2 does nothing measurable here.** It changed the top 10 for 1 query out of
5000 and moved no metric. Calling it a reranking stage that improves results would
be false. It is kept as cheap insurance for a bigger index.

Captions are not what users actually type, so there is a second benchmark of 318
short phrases in `eval/phrase_queries_v1.json`:

| Query type | n | mean relevant | P@10 | hit@1 |
|---|---|---|---|---|
| single noun (`dog`, `pizza`) | 63 | 117 | 86.3 % | 90.5 % |
| common category (`person`, `car`) | 15 | 483 | 63.3 % | 73.3 % |
| pair (`dog and couch`) | 240 | 18 | 15.1 % | 25.4 % |

```powershell
python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json
```

These are reported per row and never averaged together, because the relevant sets
run from 8 images to 2693 and one pooled average would just track difficulty.
Recall is not reported at all here: the median category covers 127 of the 5000
images, so recall@10 could not go above 7.9% even for a perfect ranker. The 15.1%
on pairs is a real weakness, single words work far better than combinations.

Image to image search scores P@10 of 72.2% against 3.9% for random ranking over
the same 500 query images. The random control belongs next to it, because the
ground truth is derived from shared COCO categories rather than written by a
person, and without a control the number has no scale.

Everything above runs on CPU in about 3.5 minutes. Only captions get encoded, the
images are already indexed, so no GPU and no Colab session is needed.

## API

| Endpoint | What it does |
|---|---|
| `GET /api/health` | is it alive, and how many images are indexed |
| `GET /api/stats` | index size, device, and which models are actually loaded |
| `GET /api/metrics` | recent search and heatmap latencies |
| `POST /api/search/text` | `{"query": "a dog", "top_k": 24}` |
| `POST /api/search/image` | multipart upload, `?top_k=` and `?pool=` go in the URL |
| `POST /api/search/image_url` | `{"url": "https://...", "top_k": 24}` |
| `GET /api/similar/{id}` | images like one already indexed |
| `GET /api/images/{id}/heatmap?query=...` | the overlay, as a base64 JPEG |

`/api/stats` reports the model that is loaded, not the one in the config, so
`rerank_model` is `null` and `rerank_mode` is `"exact-cosine"` unless a ViT-L/14
collection exists. The same rule covers the image space: `image_query_space` is
`"dinov2"` only when that collection was opened and matched the corpus, and
otherwise `null` with `image_query_reason` saying which check failed. The three
image endpoints answer 503 in that state; text search and heatmaps do not.

Uploaded and fetched images are **only used as queries** and never written into
the index. An older version added every upload to ChromaDB, which meant searching
could grow the dataset and quietly invalidate every accuracy number above.
`scripts/purge_stray_entries.py` cleans up entries left over from that.

`top_k` is how many results come back, from 1 to 50, defaulting to `RERANK_TOP_K`.
The limit is not arbitrary: stage 1 fetches `RETRIEVAL_TOP_K` candidates and stage
2 can only reorder them, so a bigger request is refused with a 422 instead of
quietly returning fewer results than asked for.

`POST /api/search/image_url` makes the server fetch a URL you give it, so it
resolves the host first and refuses private, loopback, link-local and metadata
addresses, limits the download size, and only accepts `http` and `https`.

Every `/api` route except `/api/health` is rate limited per IP. Over the limit you
get a `429` with a `Retry-After` header.

## Configuration

`backend/.env`, see `.env.example`:

| Setting | Default | Notes |
|---|---|---|
| `CLIP_RETRIEVAL_MODEL` | `ViT-B/32` | must match the model that built the index |
| `CLIP_RERANK_MODEL` | `ViT-L/14` | only loaded if `images_vitl14` exists |
| `RETRIEVAL_TOP_K` | 50 | candidates fetched from ChromaDB |
| `RERANK_TOP_K` | 24 | results returned when a request omits `top_k` |
| `SKIP_RERANK_ON_CPU` | False | turn stage 2 off completely on CPU |
| `MAX_IMAGE_UPLOAD_MB` | 10 | bigger uploads are refused |
| `HEATMAP_CACHE_MAX_FILES` | 500 | oldest cached heatmaps get deleted |
| `FRONTEND_DIST` | `frontend/dist` | if it has an `index.html`, the frontend is served at `/` |
| `RATE_LIMIT_ENABLED` | True | per-IP token buckets |
| `RATE_LIMIT_SEARCH_PER_MIN` | 60 | text search, stats, metrics |
| `RATE_LIMIT_HEAVY_PER_MIN` | 30 | heatmaps, uploads, URL fetches |
| `TRUST_FORWARDED_FOR` | False | only set True behind a proxy that rewrites the header |
| `TRUSTED_PROXY_HOPS` | 1 | how many proxies are in front |

### Rate limiting

Two endpoints cost real CPU, making a heatmap (about 335 ms uncached) and fetching
a URL, so they get a smaller budget than text search. Over the limit is a `429`
with `Retry-After`. `/api/health` is never limited, so the health check still
answers while a client is blocked.

The buckets live in this process's memory, which is right for one container and
wrong for anything scaled out. `TRUST_FORWARDED_FOR` exists because behind a proxy
every request comes from the same socket and the forwarded header is the only way
to tell clients apart, while with no proxy that same header is whatever the caller
typed and would defeat the limiter completely.

When it is trusted, the header is read **from the right**, `TRUSTED_PROXY_HOPS`
entries in. Proxies append to it, so the leftmost entry is the caller's, and keying
on that gives every request a fresh budget while still looking like it works.

One real limitation: everyone behind the same NAT counts as one client. For a
public demo that is the right trade, but a whole lecture hall shares one budget.

## Tests

```powershell
pytest                  # everything
pytest -m "not slow"    # 209 tests, a few seconds
pytest -m slow          # 15 tests that load the real CLIP weights
cd frontend; npm run test -- --run    # 89 frontend tests
```

The `slow` tests are the important ones for explainability. They check that two
different queries give two different heatmaps and that the map is not the
degenerate fallback. Those are the assertions that would have caught the silent
failure described above, and no CI could run them without downloading 338 MB of
weights, so run them locally before touching the attention code.

`.gitlab-ci.yml` runs the fast suite, `ruff check`, `ruff format --check` and a
frontend build on every push to this repository. It is the only pipeline that
runs. A GitHub Actions port of it lived in `.github/workflows/ci.yml` until
GitHub stopped being a remote, and was deleted then: a workflow file stays in the
tree looking alive after the remote it belonged to is removed, which is worth
noticing before trusting a green badge. The one file left under `.github/` is
`deploy-hf.yml`, which is documented below and is inert without its two settings.

## Deployment

The container is one process on one port. Uvicorn serves the API, the `/media`
files and the built React app from the same place, so there is no CORS setup and
no second service. The index (82 MB) and the CLIP weights (338 MB) are both baked
into the image, so a cold start reads local files.

```powershell
docker compose up --build                          # build and run on :8000
python scripts/smoke_deploy.py http://localhost:8000
```

`smoke_deploy.py` is the real check. It runs over HTTP from outside and verifies
the index really holds 5000 images, that the frontend is not covering `/api`, that
every image URL gives back actual bytes, that `top_k` is honoured and its limit
refused, that the rate limiter stops a flood, and that two different queries give
two byte-different heatmaps for the same image.

That last check is the point of the whole script. A heatmap that ignores its query
still draws a convincing picture, which is how the original bug survived for
months. A green build proves nothing on its own.

### Hugging Face Spaces

The image is built for a free Docker Space: it runs as UID 1000, reads `$PORT`,
and trusts `X-Forwarded-For` because the platform handles TLS in front of the
container. `docker-compose.yml` sets that flag back to `False` for local runs,
where there is no proxy.

One-time setup:

1. Create a **Docker** Space and clone it next to this repo.
2. Commit the index into the Space with git-lfs. It is gitignored here and never
   goes through CI, so this is a manual one-time push. Run it from the Space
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
   Then check `git lfs ls-files | wc -l`, which should report about 5000 files. A
   count of 0 means the tracking rules were added after the files were staged, and
   the index has just been committed as plain text.
3. In the GitHub mirror — `deploy-hf.yml` is a GitHub Actions workflow, so the
   deploy runs there and not on GitLab — add a write-scoped Hugging Face token as
   the `HF_TOKEN` secret and the Space id (`owner/name`) as the `HF_SPACE` variable.

After that `.github/workflows/deploy-hf.yml` pushes the code to the Space on every
green `main`. It syncs code only and skips `data/`, so a deploy cannot wipe the
index. A Space that builds perfectly and then serves zero images is the failure
worth designing against. Until both settings exist the workflow says "not
configured" and passes.

Check a deployed Space the same way as a local one:

```powershell
python scripts/smoke_deploy.py https://<owner>-<space>.hf.space
```

The build also fails on purpose if the index arrives as git-lfs pointer files,
which would otherwise give a green build serving an empty index.

## Layout

```
backend/
  app.py                  app wiring: middleware, media mounts, routers, frontend mount
  routes/
    search.py             text, upload, image-URL and find-similar endpoints
    images.py             the heatmap endpoint
    system.py             health, stats, metrics
  api_schemas.py          request and response models, top_k/pool bounds
  engine_state.py         the one engine instance the routes read
  search_engine.py        the three stages
  search_types.py         result dataclasses and the two failure types
  image_index.py          every ChromaDB call: collections, queries, path resolution
  heatmap_service.py      heatmap cache, eviction, render
  metrics.py              rolling latency buckets
  image_intake.py         upload decoding, size limits, SSRF guard
  config.py               settings, reads backend/.env
  ratelimit.py            per-IP token buckets
  pipeline.py             the indexing code itself
  models/
    clip_encoder.py       CLIP wrapper, attention rollout, Grad-CAM
    dino_encoder.py       DINOv2 wrapper, the image-query space
    cross_encoder.py      stage 2, and the optional ViT-L/14 mode
    attention_viz.py      draws the heatmap overlay
frontend/src/
  App.jsx                 layout only; composes the pieces below
  hooks/useImageSearch.js the search-mode state machine and the query it runs
  constants.js            result counts, pool sizes, example queries, mode labels
  components/             search bar, results grid, image card, heatmap popup
  lib/search.js           search mode logic, kept out of the component to be testable
  services/api.js         axios client
data/
  chroma_db/              ChromaDB: images (CLIP, 5000) and images_dinov2_b14 (5000)
  thumbnails/             5000 JPEGs at 256 px, the only image files that exist
  images/                 empty on purpose, see "Get an index first"
  annotations_raw/        COCO annotations, only the evaluation scripts need these
notebooks/                Colab notebooks for indexing and evaluating
scripts/                  indexing, evaluation, figures, deployment checks
tests/                    169 fast tests plus 15 that load the real model
reports/                  supervisor reports, measurements, deployment evidence
frontend/dist/            the built React bundle, committed so RUN_ME needs no Node
Dockerfile                three stages: npm build, pip install, slim runtime
docker-compose.yml        the same image locally on :8000
RUN_ME.bat                double-click launcher, checks then starts, opens browser
scripts/run_me.ps1        what RUN_ME.bat actually runs
```

Everything under `data/` is gitignored. `frontend/dist/` deliberately is not — see
the comment in `.gitignore`.

### Scripts

| Script | What it does | Needs a model? |
|---|---|---|
| `index_images.py` | build the index from local images | yes, loads CLIP |
| `evaluate_retrieval.py` | Recall@K and MRR, or P@10 for phrases | yes, text encoder only |
| `evaluate_image_search.py` | image to image accuracy, with a random control | no |
| `build_query_set.py` | build the phrase benchmark from COCO annotations | no |
| `compare_runs.py` | compare two runs query by query | no |
| `import_vitl14.py` | import ViT-L/14 vectors as a second collection | no |
| `purge_stray_entries.py` | remove uploads that got into the index | no |
| `smoke_deploy.py <url>` | the real deployment check, over HTTP | no |
| `capture_demo.py <url>` | record what the demo queries return | no |
| `generate_heatmap_examples.py` | render `media/heatmap_examples.png` | yes, or `--api <url>` |
| `measure_container_latency.py` | Docker against host latency, interleaved | no |
| `verify_data_cleanup.py [dir]` | check the index and thumbnails agree | no |
| `evaluate_heatmap.py` | pointing game over 1200 COCO objects | yes, per arm |
| `diagnose_heatmap_category.py` | why one category misses, with overlays | only with `--against` |
| `render_architecture.py` | regenerate `reports/architecture.svg` | no |
| `index_dinov2.py` | build the DINOv2 collection from the same images | yes, loads DINOv2 |

## Roadmap

- Build the `images_vitl14` collection so stage 2 becomes a real reranker, and
  measure whether it beats the 30.4% / 65.9% baseline above. Recall@50 says there
  is 58.6 points of room, so it is the one open question worth answering.
- Go from val2017 (5k) to train2017 (118k) and measure the latency again. This
  breaks the current deployment though: 118k images do not belong baked into a
  container image, so the index would have to move to a mounted volume.
- Improve two-word queries. P@10 is 86.3% on single nouns and 15.1% on pairs, so
  the model is not combining terms well.

## Credits

CLIP is by OpenAI. The dataset is [MS-COCO](https://cocodataset.org) 2017.
Attention Rollout follows Abnar & Zuidema (2020), and the query-conditional map is
Grad-CAM (Selvaraju et al.) applied to the vision transformer.
