# Coordinator Guide

## One-minute explanation

This project is a zero-shot image-search engine over 5,000 MS-COCO images. A
user can describe an image, upload one, paste an image URL, or capture a photo.
The system retrieves visually related images, then explains one selected result
with a heatmap showing which image regions contributed to its match.

The project contribution is not a new neural network. It is the complete,
measured pipeline: indexed embeddings, approximate retrieval, exact re-scoring,
query-dependent explanations, a usable interface, and tests for the places where
visual-search systems commonly become misleading.

## Live demo

**https://zsadigzade.github.io/image-search-demo/** — no install, no server.

The permanent demo is a static site, because no free host runs PyTorch (Hugging Face
Docker Spaces now require a paid plan; Netlify, Vercel and GitHub Pages serve files
only). The models therefore run in the visitor's browser, and every piece that moved
there was measured against the backend before it shipped:

- **Text search** — CLIP ViT-B/32 text encoder, fp16 ONNX (~127 MB, downloaded once).
  Same top result as PyTorch on 318/318 benchmark phrases; the default 8-bit export was
  rejected at 41.5 %. `reports/metrics/runs/browser-text-encoder.json`.
- **Text heatmap** — identical method. The gradient is linear in the text vector, so
  each image ships a precomputed 49x512 basis and the browser multiplies it by the
  query. The renderer was ported line for line and is tested against the backend's
  pixels; a live overlay differs from the backend's by 0.1 grey levels on average.
- **Find similar** — ranks the stored DINOv2 vectors, no model needed; identical to
  the backend's 24 results in order.
- **Upload search and the image heatmap** — DINOv2 fp16 in the browser (~173 MB, loaded
  on first use). The first measurement failed its own rule (88 % same top result) and
  was traced to the browser's image resize; with the backend's resize ported exactly,
  98.5 % same top result and map correlation 0.997.
  `reports/metrics/runs/browser-image-encoder.json`.
- **Image URL search** works only for sites that allow other pages to read their
  images; for the rest the demo says so and asks for an upload.

The first search on a new device waits for the model download. After that, a text
search takes about 120 ms; an image query takes a few seconds, because the browser
runs DINOv2 on the CPU.

## Demonstration script

1. Open the live demo, or run `RUN_ME.bat` and wait for the browser.
2. Search `a red double decker bus`. Result 1 is `000000001584`.
3. Point out the result count, score, timing, model, and candidate pool.
4. Open the result and turn on its heatmap. Explain that it is generated on demand.
5. Search `a vintage red bus`. The same image is result 1 again; open it and compare
   the two maps. The shift is real but modest. Do not improvise a pair on the day: a
   query that only narrows another barely moves the map, and a contrasting query
   usually does not retrieve the same image.
6. Upload a photo to demonstrate image-to-image search.
7. Search `a person welding metal` to show that the corpus is closed-domain:
   the system returns nearest images, not a guaranteed true match.

## Explain the pipeline

```text
query -> embedding -> ChromaDB retrieval -> exact cosine re-score -> results
                                                              -> heatmap on demand
```

- **CLIP** maps text and images into a shared space for text retrieval.
- **DINOv2** handles image-query retrieval and is better for that measured task.
- **ChromaDB/HNSW** makes retrieval fast but approximate.
- **Exact cosine** checks the retrieved candidate pool in the same space.
- **Saliency** explains the selected result, not the entire search page.

## Numbers worth remembering

- Corpus: 5,000 COCO validation images, 80 categories.
- Single-noun P@10: 86.3%.
- Two-term P@10: 15.1%; compound concepts are a known weakness.
- Image-query P@10: 80.9% with DINOv2, compared with 72.2% for CLIP.
- Text-search latency: roughly 80 ms on the measured CPU host.

## Likely questions

**Is stage 2 a reranker?** Not in the demo you are watching. On the laptop it is
exact cosine re-scoring in the same embedding space — it corrects approximate
ordering among retrieved images and nothing more: 1 reorder in 5,000 caption
queries. The Docker image turns on a second model, ViT-L/14, which *is* a
reranker; it was adopted under a rule fixed before the number existed (P@10
+1.58 pp, CI [+0.43, +2.77]) and is off here because it costs +155 ms per query
and 1.9 GB of RAM. `/api/stats` names whichever is actually loaded.

**Why does an unsupported query still return results?** Nearest-neighbour
search always ranks the available corpus. There is no calibrated “no match”
threshold, so the UI states this limitation instead of hiding it.

**Why is the heatmap not shown during search?** It is expensive and only useful
for an image the user wants to inspect. It runs after opening one result.

**Does a hot area prove the model understood the object?** No. It is a measured
localisation aid, not confidence or causal proof. The project reports controls
and refuses non-informative maps.

**Why use two models?** CLIP supports text-to-image retrieval. DINOv2 gives
better measured image-query retrieval and explains that path in its own space.

**How does a static website run the search?** The 5,000 image vectors are
precomputed and shipped as files; the browser encodes only the query, with an ONNX
export of the same model, and ranks by exact cosine. Nothing typed or uploaded leaves
the visitor's machine.

**Is the live demo the same system as the laptop?** Yes, and measured so. Text search,
the text heatmap and Find similar match the laptop exactly. Upload search and the
image heatmap match to within what the browser's arithmetic allows: the same top
result on 98.5 % of 200 test images. It has no ViT-L/14 reranker, which the laptop
does not run either.

**What happens if the index is missing?** `/api/health` reports the indexed
count. `RUN_ME.bat` checks this before starting the demo.

## Where to point in the code

- Pipeline: `backend/retrieval_engine.py`, `backend/pipeline.py`
- Heatmaps: `backend/models/attention_viz.py`
- API: `backend/routes/`
- Frontend: `frontend/src/App.jsx` and `frontend/src/components/`
- Live demo: `frontend/src/services/browserApi.js` (the search engine in the
  browser), `frontend/src/lib/heatmapRenderer.js` (the ported renderer),
  `scripts/export_pages.py` and `scripts/export_clip_saliency.py` (what it ships)
- Tests: `tests/` and `frontend/src/**/*.test.*`
- Measurements: `reports/metrics/`

## Closing statement

The strongest claim is engineering correctness backed by measurement: the
system works end to end, its limitations are visible, and its explanations are
tested rather than presented as decoration.
