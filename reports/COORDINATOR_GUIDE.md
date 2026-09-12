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

## Demonstration script

1. Run `RUN_ME.bat` and wait for the browser.
2. Search `a red double decker bus`.
3. Point out the result count, score, timing, model, and candidate pool.
4. Open a result. Explain that the heatmap is generated on demand.
5. Search `a bus on a city street`, open the same image, and compare maps.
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

**What happens if the index is missing?** `/api/health` reports the indexed
count. `RUN_ME.bat` checks this before starting the demo.

## Where to point in the code

- Pipeline: `backend/search_engine.py`, `backend/pipeline.py`
- Heatmaps: `backend/models/attention_viz.py`
- API: `backend/routes/`
- Frontend: `frontend/src/App.jsx` and `frontend/src/components/`
- Tests: `tests/` and `frontend/src/**/*.test.*`
- Measurements: `reports/metrics/`

## Closing statement

The strongest claim is engineering correctness backed by measurement: the
system works end to end, its limitations are visible, and its explanations are
tested rather than presented as decoration.
