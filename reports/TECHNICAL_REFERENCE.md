# Technical Reference

## Claim

This project is an evaluated, zero-shot image-search system. It retrieves
5,000 MS-COCO images from text or image queries, then explains selected results
with a query-conditioned saliency map. It does not train or fine-tune a model.

## Pipeline

1. **Encode.** Text uses CLIP ViT-B/32. Image queries use DINOv2 ViT-B/14.
   Embeddings are L2-normalised.
2. **Retrieve.** ChromaDB uses an HNSW cosine index. The default candidate pool
   is 50 images.
3. **Re-score.** The default stage 2 computes exact cosine over those candidates
   in the same embedding space. It can correct approximate-index ordering but
   cannot recover an image absent from the pool.
4. **Explain.** Text queries use CLIP gradient-times-activation on a 7x7 patch
   grid. Image queries use DINOv2 patch similarity on a 16x16 grid. The map is
   generated only after a user opens a result.

## Why the design is defensible

- Image embeddings are computed offline, so text search needs one text encode
  and a vector lookup rather than 5,000 image forward passes.
- Stage 2 is named honestly as re-scoring, not a cross-encoder reranker.
- Heatmaps are query-dependent: changing the query can change the map for the
  same image.
- The map uses the model's crop geometry. It is not stretched over pixels the
  model never saw.
- Non-informative maps are refused instead of showing a confident-looking
  arbitrary hot spot.
- Heatmap rendering uses a monotonic blue-to-warm palette and versioned cache
  fingerprints, so renderer changes invalidate old overlays.

## Measured results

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

The saliency families are different tasks and must not be compared as though
they were one metric. Detailed protocols and raw runs live in `reports/metrics/`.

## Known limits

- COCO is a closed, category-biased corpus. The system returns nearest images
  for unsupported concepts instead of detecting “no true match”.
- HNSW recall is bounded by the candidate pool. Increasing the pool improves
  the ceiling at a small latency cost.
- Compound text concepts are difficult because CLIP embeds the whole phrase as
  one vector.
- A heatmap is a localisation aid, not a probability, confidence score, or
  causal proof.

## API surface

- `GET /api/health`: readiness and indexed-image count.
- `GET /api/stats`: models, score anchors, heatmap method, and timings.
- Search routes: text, uploaded image, image URL, and similar-image search.
- `GET /api/images/{image_id}/heatmap`: explanation image and method metadata.

## Code map

- `backend/search_engine.py`: coordinates retrieval, re-scoring, and heatmaps.
- `backend/models/`: CLIP, DINOv2, and attention rendering.
- `backend/routes/`: FastAPI endpoints.
- `frontend/src/App.jsx`: page state and view composition.
- `frontend/src/components/`: search bar, results, pipeline details, and modal.
- `tests/`: API, ranking, geometry, heatmap, and serving checks.
- `scripts/` and `notebooks/`: indexing, evaluation, calibration, and reports.

## Reproduce

```powershell
pytest -q
cd frontend; npm test -- --run; npm run build
```

Run the demo with `RUN_ME.bat`. For the coordinator-facing explanation, see
`reports/COORDINATOR_GUIDE.md`.
