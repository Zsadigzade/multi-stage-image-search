# Naming change, 2026-09-16 — "search" became "retrieval"

The project is now called **Multi-Stage Image Retrieval**. The code, the HTTP
paths and the living documents were renamed with it. The measurement documents in
this directory were **not**: a protocol registered before its run, and the result
file that answers it, are evidence of what was decided when, and rewriting their
text after the numbers exist is exactly what pre-registration is meant to prevent.

So the older files in `reports/metrics/`, `reports/SUPERVISOR_REPORT_STAGE1.md`
and `reports/SUPERVISOR_REPORT_STAGE2.md` still name the old paths and modules.
They are not stale results. Read them with this map.

| Was | Is |
|---|---|
| `POST /api/search/text` | `POST /api/retrieve/text` |
| `POST /api/search/image` | `POST /api/retrieve/image` |
| `POST /api/search/image_url` | `POST /api/retrieve/image_url` |
| `GET /api/similar/{image_id}` | unchanged |
| `GET /api/images/{image_id}/heatmap` | unchanged |
| `backend/search_engine.py` | `backend/retrieval_engine.py` |
| `backend/search_types.py` | `backend/retrieval_types.py` |
| `backend/routes/search.py` | `backend/routes/retrieval.py` |
| `SearchEngine` | `RetrievalEngine` |
| `SearchResponse`, `SearchResult` (and `*Out`) | `RetrievalResponse`, `RetrievalResult` |
| `engine.search_text / search_image / search_similar` | `engine.retrieve_text / retrieve_image / retrieve_similar` |
| `frontend/src/lib/search.js` | `frontend/src/lib/retrieval.js` |
| `useImageSearch` | `useImageRetrieval` |
| `searchText / searchImage / searchImageUrl / searchSimilar` | `retrieveText / retrieveImage / retrieveImageUrl / retrieveSimilar` |

Two names did **not** change, and neither is an oversight:

- **The ChromaDB collections are still `images` and `images_dinov2_b14`.** They
  live in `data/`, which is not in the repository, so a rename here would
  silently invalidate every index already built by the Colab notebook and every
  run artifact an evaluator reproduces byte-for-byte.
- **The rate limiter's normal-traffic bucket is still called `search`**, because
  it is named after `RATE_LIMIT_SEARCH_PER_MIN` and `RATE_LIMIT_SEARCH_BURST`,
  which are read from `.env` files outside the repository. Renaming the setting
  would drop the limits a deployment already has configured.

No measurement changed. The renaming commits are `c8da582`, `194c753` and
`7283b2d`; the suite was 335 pytest and 200 vitest before and after.
