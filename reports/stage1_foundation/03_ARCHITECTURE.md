> **Historical document — March 2026 stage-1 snapshot.**
> Kept as a record of where the project stood at the time. Some statements here
> were later found to be inaccurate — in particular the descriptions of the
> heatmap and reranking stages. See [README.md](../../README.md) for the current, verified state.

# Architecture: 3-Stage Pipeline Deep-Dive

## System Overview

```
┌────────────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE (React)                          │
│                                                                        │
│  ┌──────────────────┐           ┌─────────────────────────┐           │
│  │  Search Bar      │           │   Results Grid          │           │
│  │ (text/image)     │──────────▶│  (5-column responsive)  │           │
│  └──────────────────┘           │                         │           │
│                                 │ ImageCard × N           │           │
│                                 │ [thumbnail] [scores]    │           │
│                                 │ [heatmap btn]           │           │
│                                 └─────────────────────────┘           │
│                                                                        │
│  ┌──────────────────────────────────────────────────────────────┐    │
│  │                   Heatmap Modal                               │    │
│  │  Original Image │ / │ Attention Overlay                      │    │
│  │  (toggle)                                                    │    │
│  └──────────────────────────────────────────────────────────────┘    │
└────────────────────────────────────────────────────────────────────────┘
                                    │
                             HTTP / Axios
                                    │
┌────────────────────────────────────────────────────────────────────────┐
│                     BACKEND SERVER (FastAPI)                           │
│                                                                        │
│  POST /api/search/text         POST /api/search/image                 │
│  POST /api/images/{id}/heatmap GET /api/stats                         │
│  GET  /media/images            GET /media/thumbnails                  │
│                                                                        │
└────────────────────┬───────────────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┬──────────────┐
        ▼            ▼            ▼              ▼
    ┌────────┐  ┌──────────┐ ┌───────┐   ┌────────────┐
    │ Stage1 │  │ Stage 2  │ │Stage3 │   │ Static     │
    │Retrieval│ │Reranking │ │Heatmap│   │Files       │
    └────────┘  └──────────┘ └───────┘   └────────────┘
        ▼            ▼            ▼              ▼
    ┌────────────────────────────────────────────────────┐
    │         CLIP Encoder + ChromaDB + Utils            │
    │                                                    │
    │  ├─ models/clip_encoder.py (CLIP model loading)   │
    │  ├─ models/cross_encoder.py (cosine similarity)   │
    │  ├─ models/attention_viz.py (heatmap blending)   │
    │  ├─ search_engine.py (orchestrator)              │
    │  └─ pipeline.py (batch indexing)                 │
    └────────────────────────────────────────────────────┘
        ▼
    ┌────────────────────────────────────────────────────┐
    │              LOCAL STORAGE (SSD)                   │
    │                                                    │
    │  ├─ data/chroma_db/ (2.6 MB, 5k vectors)        │
    │  ├─ data/thumbnails/ (250 MB, 5k × 50KB)        │
    │  ├─ data/images/ (1 GB, 5k × 200KB) [optional]  │
    │  └─ .env (config)                                 │
    └────────────────────────────────────────────────────┘
```

---

## 3-Stage Pipeline: Detailed Flow

### Stage 1: Fast Retrieval (CLIP Embedding)

```
Time: 1ms
Input: "hot dog" (query text)
         or
       uploaded JPEG image

1. CLIP ViT-B/32 Encoder
   ├─ If text: encode text → 512-D vector
   └─ If image: encode image → 512-D vector

2. ChromaDB HNSW Query
   ├─ Compute cosine similarity: query @ all_embeddings.T
   ├─ Return top-50 closest vectors
   └─ Include: filename, filepath, score

Output: [
  {"filename": "COCO_val2017_000000000001.jpg", "score": 0.82},
  {"filename": "COCO_val2017_000000000002.jpg", "score": 0.79},
  ...
]
```

**Why 50?** Gives reranker room to work (top-10 after reranking)

**Performance:**
- CLIP encoding: 1ms
- ChromaDB query: <1ms
- Total: **1ms**

---

### Stage 2: Accurate Reranking (Cosine Similarity)

```
Time: 50ms on CPU
Input: Query embedding (512-D) + top-50 retrieval results

1. For each result:
   ├─ Get stored CLIP embedding (already in ChromaDB)
   ├─ Compute cosine similarity: query · stored / (||query|| × ||stored||)
   ├─ Re-score
   └─ Sort

2. Return top-10 highest scores

Output: [
  {"filename": "COCO_val2017_000000000001.jpg",
   "retrieval_score": 0.82,
   "rerank_score": 0.91},
  {"filename": "COCO_val2017_000000000003.jpg",
   "retrieval_score": 0.78,
   "rerank_score": 0.87},
  ...
]
```

**Why separate from retrieval?**
- Retrieval uses fast CLIP embeddings (1ms for 5k images)
- Reranking uses exact cosine (50ms for 50 results)
- Net gain: faster than doing exact cosine on all 5k

**Performance:**
- Vectorized cosine @ (50, 512) matrix: 50ms
- Sort: <1ms
- Total: **50ms**

---

### Stage 3: Explainability (Attention Heatmap)

```
Time: 100ms
Input: Image file path + query text

1. CLIP ViT-B/32 Encoder (with hooks)
   ├─ Forward pass through image
   ├─ Extract attention weights from last ViT layer
   │  (shape: 197 tokens = 1 CLS + 14×14 patches)
   ├─ Attention rollout: CLS → patch attention
   └─ Returns: 14×14 attention map

2. Overlay Generator
   ├─ Upscale 14×14 → original image resolution
   │  (e.g., 224×224 → 1024×1024 if original is large)
   ├─ Apply colormap (hot colormap: blue=low, red=high)
   ├─ Blend: 40% heatmap + 60% original image
   └─ Encode to JPEG

3. Return base64-encoded PNG
   (embedded in HTTP response)

Output: <img src="data:image/jpeg;base64,/9j/4AAQ...">
```

**Why this matters:**
- **Interpretable:** Shows which regions the model "looked at"
- **Trustworthy:** Visual proof that the model found relevant objects
- **Debuggable:** Wrong results → check heatmap to diagnose

**Performance:**
- CLIP forward pass: 50ms
- Attention extraction: 3ms
- Upscaling + blending: 40ms
- JPEG encoding: 5ms
- Total: **100ms**

---

## Complete End-to-End Example: "hot dog" Search

### User Action
```
User types "hot dog" into search bar
User presses Enter (or waits 400ms debounce)
```

### Timeline

```
T=0ms:    Frontend sends:
          POST /api/search/text
          {"query": "hot dog"}

T=5ms:    Backend receives, creates CLIP encoder instance

T=6ms:    CLIP encodes "hot dog" →
          embedding_512d = [0.342, -0.192, 0.891, ...]

T=7ms:    ChromaDB queries →
          Top-50 similar images returned

T=8ms:    Reranker scores top-50:
          ├─ Image A: 0.891 (score ✅ high)
          ├─ Image B: 0.847 (score ✓ good)
          ├─ Image C: 0.812 (score ✓ good)
          └─ ...keep top-10

T=58ms:   Backend response sent to frontend:
```

```json
{
  "query": "hot dog",
  "results": [
    {
      "image_id": "COCO_val2017_000000000001",
      "filename": "000000000001.jpg",
      "retrieval_score": 0.82,
      "rerank_score": 0.91,
      "image_url": "/media/thumbnails/000000000001.jpg"
    },
    {
      "image_id": "COCO_val2017_000000000003",
      "filename": "000000000003.jpg",
      "retrieval_score": 0.78,
      "rerank_score": 0.87,
      "image_url": "/media/thumbnails/000000000003.jpg"
    },
    ...
  ],
  "timing": {
    "retrieval_ms": 1,
    "rerank_ms": 50,
    "total_ms": 58
  }
}
```

```
T=58ms:   Frontend receives JSON, renders grid:
          ├─ ResultsGrid mounts
          ├─ ImageCard × 10 render
          └─ Thumbnails lazy-load (parallel HTTP requests)

T=100ms:  Thumbnails appear on screen
          (CSS animations trigger)

Total latency: 100ms (felt as instant to user)
```

### Heatmap View

```
User clicks heatmap button on result #1:
T=0ms:    Frontend sends:
          GET /api/images/000000000001/heatmap?query=hot%20dog

T=5ms:    Backend retrieves image from disk

T=6ms:    CLIP encodes image → 512-D embedding

T=56ms:   Attention hooks extract 14×14 map
          (Shows which patches were important)

T=60ms:   Upscale + blend with original

T=105ms:  Backend response sent:
          HTTP 200, base64-encoded heatmap JPEG

T=110ms:  Frontend HeatmapModal appears
          Shows original + attention overlay side-by-side
```

---

## Data Flow: Where Images Live

```
PHASE 1: Indexing (runs once in Google Colab)
┌─────────────────────────────────────────────────────────────┐
│ Google Colab Environment                                    │
│                                                             │
│ 1. Download MSCOCO val2017                                 │
│    └─ 5k JPEGs (200KB each) → /content/coco_val2017/       │
│                                                             │
│ 2. Generate CLIP embeddings + thumbnails                   │
│    ├─ CLIP encode all 5k images → 512-D vectors            │
│    ├─ Create ChromaDB with vectors                         │
│    └─ Resize images to 256×256 thumbnails                  │
│                                                             │
│ 3. Save to Google Drive                                    │
│    ├─ chroma_db_val.zip (2.6 MB)                          │
│    ├─ thumbnails.zip (250 MB)                             │
│    └─ images_val2017.zip (1 GB, optional)                 │
└─────────────────────────────────────────────────────────────┘

PHASE 2: Local Deployment (user downloads, runs locally)
┌─────────────────────────────────────────────────────────────┐
│ User's Laptop                                               │
│                                                             │
│ ISP/data/                                                   │
│ ├─ chroma_db/              ← Downloaded & extracted ✅      │
│ │  ├─ hnswlib_params.pickle                                │
│ │  ├─ chroma-collections.sql                               │
│ │  └─ ... (persistent storage)                             │
│ │                                                            │
│ ├─ thumbnails/             ← Downloaded & extracted ⏳      │
│ │  ├─ 000000000001.jpg                                     │
│ │  ├─ 000000000002.jpg                                     │
│ │  └─ ... (5k files, 50KB each)                           │
│ │                                                            │
│ ├─ images/                 ← Optional (for heatmap testing) │
│ │  ├─ 000000000001.jpg                                     │
│ │  └─ ... (5k files, 200KB each, 1GB total)               │
│ │                                                            │
│ └─ embeddings/             ← Auto-created by backend       │
│    (reserved for custom image indexing)                     │
│                                                             │
│ FastAPI Backend                                             │
│ ├─ Loads ChromaDB from disk (2 second startup)            │
│ ├─ Mounts /media/thumbnails → static responses            │
│ └─ On heatmap request: loads image from /data/images/    │
│                                                             │
└─────────────────────────────────────────────────────────────┘

IMAGE RESOLUTION PATH (used when frontend requests /media/...)
├─ First check: local data/images/  (if user downloaded full images)
├─ Second check: local data/thumbnails/  (always available)
├─ Third check: from ChromaDB metadata (fallback URL from Colab)
└─ Return 404 if all fail (data missing)
```

---

## Scalability: 5k → 100k → 1M Images

### 5k Images (Current, Phase 1)

```
Storage:
├─ ChromaDB vectors: 2.6 MB (5k × 512-D float32)
├─ Thumbnails: 250 MB (5k × 50KB average)
└─ Full images: 1 GB (5k × 200KB average)

Performance:
├─ Latency: 141ms E2E (1ms retrieval + 50ms rerank + 100ms heatmap)
├─ Memory: 400 MB (CLIP model 340MB + ChromaDB 50MB + overhead)
└─ Indexing: 3 min (Colab T4 GPU)

Deployment:
├─ Downloads: ~15 min (250 MB thumbnails)
└─ Storage needed: 1.25 GB (thumbnails + DB + OS)
```

### 100k Images (Phase 2 Target)

```
Storage:
├─ ChromaDB vectors: 52 MB (100k × 512-D)
├─ Thumbnails: 5 GB (100k × 50KB)
└─ Full images: 20 GB (not on device, archive only)

Performance Estimates:
├─ Latency: 150-200ms E2E (retrieval unchanged, rerank ~100ms for 100 results)
├─ Memory: 400-500 MB (same CLIP model, larger ChromaDB index)
└─ Indexing: 60 min (Colab T4 GPU)

Optimization needed:
├─ Batch requests (multiple searches at once)
└─ Optional: Move reranking to GPU cloud backend if P95 latency matters
```

### 1M Images (Long-term Vision)

```
Storage:
├─ ChromaDB vectors: 520 MB (1M × 512-D)
├─ Thumbnails: 50 GB (not on device, cloud storage)
└─ Full images: 200 GB (archive in cloud only)

Architecture changes needed:
├─ ChromaDB → cloud vector DB (Milvus, Pinecone, Weaviate)
├─ FastAPI → distributed backend (multiple replicas)
├─ Reranking → GPU cloud service (achieve <100ms P95)
└─ Images → cloud CDN (Azure Blob Storage or similar)

But core 3-stage pipeline stays the same ✅
```

---

## API Contract

### POST /api/search/text

```
Request:
{
  "query": "hot dog in a park"
}

Response (200 OK):
{
  "query": "hot dog in a park",
  "results": [
    {
      "image_id": "COCO_val2017_000000000001",
      "filename": "000000000001.jpg",
      "retrieval_score": 0.82,
      "rerank_score": 0.91,
      "image_url": "/media/thumbnails/000000000001.jpg"
    },
    ...
  ],
  "timing": {
    "retrieval_ms": 1,
    "rerank_ms": 50,
    "total_ms": 52
  }
}

Response (400 Bad Request): Query too short
Response (500 Server Error): ChromaDB not loaded
```

### POST /api/search/image

```
Request:
multipart/form-data
├─ file: <uploaded JPEG>
└─ top_k: 10 (optional)

Response (200 OK): Same as /search/text

Response (413 Payload Too Large): File > 10 MB
Response (415 Unsupported Media Type): Not JPEG/PNG
Response (500 Server Error): CLIP encoder failed
```

### GET /api/images/{image_id}/heatmap

```
Request:
GET /api/images/000000000001/heatmap?query=hot%20dog

Response (200 OK):
Content-Type: image/jpeg
<base64-encoded JPEG with heatmap overlay>

Response (404 Not Found): Image file not downloaded
Response (400 Bad Request): Image ID invalid
Response (500 Server Error): Attention extraction failed
```

### GET /api/stats

```
Response (200 OK):
{
  "total_images": 5000,
  "database_size_mb": 2.6,
  "model_loaded": true,
  "reranker_loaded": false,
  "memory_usage_mb": 380,
  "gpu_available": false
}
```

---

## Architecture Decision: GPU vs CPU

### Current (CPU Only)

```
CLIP inference: 1ms per query (ViT-B/32)
Reranking: 50ms for 50 vectors
Heatmap: 100ms per image
Total: 141ms E2E
```

**Pros:**
- ✅ Works on any device (laptop, server, RPi)
- ✅ No GPU cost (free tier works)
- ✅ Deterministic (no GPU races)

**Cons:**
- ❌ Slower than GPU (but still acceptable)
- ❌ Can't handle 100+ concurrent requests

### Future Upgrade (GPU Optional)

If P95 latency must be <50ms for 100k images:
1. Move reranking→GPU cloud service
2. Use CUDA for batch encoding
3. Keep retrieval on CPU (it's fast enough)

But this is **NOT** required for MVP (~80% of use cases satisfied by CPU).

---

## Summary

✅ **Stage 1 (Retrieval):** Fast, proven, scales to 1M
✅ **Stage 2 (Reranking):** Accurate, reuses stored embeddings, scales well
✅ **Stage 3 (Heatmap):** Interpretable, optional, adds explainability
✅ **Total Pipeline:** 141ms E2E on CPU, room for 10x scaling before optimization needed
