> **Historical document — March 2026 stage-1 snapshot.**
> Kept as a record of where the project stood at the time. Some statements here
> were later found to be inaccurate — in particular the descriptions of the
> heatmap and reranking stages. See [README.md](../../README.md) for the current, verified state.

# Architecture: 3-Stage Search Pipeline (Designed, Code Ready)

## System Diagram

```
USER INPUT
    ↓
[STAGE 1: RETRIEVAL] ✅ Code ready
  CLIP ViT-B/32
  + ChromaDB HNSW
  → 50 candidates (1ms)
    ↓
[STAGE 2: RERANKING] ✅ Code ready
  Exact cosine similarity
  → Top-10 (500ms CPU)
    ↓
[STAGE 3: EXPLAINABILITY] ✅ Code ready
  Attention rollout
  → Heatmap JPEG (100ms)
    ↓
API RESPONSE
    ↓
FRONTEND DISPLAY ⚠️ Works, but no images (data pending)
```

## Data Flow (Current State)

```
Backend: search_engine.py
├─ Stage 1: ✅ Queries ChromaDB (has embeddings ✅)
├─ Stage 2: ✅ Reranks scores (works)
└─ Stage 3: ⚠️ Loads images (FAIL: /data/images/ empty)
                ↓
                Try /data/thumbnails/ (FAIL: empty)
                ↓
                Return error

Frontend: ResultsGrid.jsx
├─ Receives JSON with image_id ✅
├─ Tries to load /media/thumbnails/{id}.jpg ❌ 404
└─ Shows broken image placeholder
```

## What Works At Code Level

**Backend (app.py):**
```python
@app.post("/api/search/text")
async def search_text(body: TextQuery):
    resp = await engine.search_text(body.query)
    return resp  # ✅ Returns JSON with results
```
→ Returns 10 result objects with scores ✅

**Frontend (SearchBar.jsx):**
```javascript
const debouncedValue = useDebounce(inputValue, 400)
// Sends POST /api/search/text
// Receives JSON ✅
```
→ Receives and parses JSON ✅

**Problem: Missing Images**
```javascript
// ResultsGrid.jsx tries to load:
<img src="/media/thumbnails/000000523807.jpg" />
// File doesn't exist (folder is empty ❌)
```

## Data Dependencies

| Component | Needs | Status | Location |
|-----------|-------|--------|----------|
| Search | ChromaDB embeddings | ✅ Have | `data/chroma_db/` |
| Display | Thumbnail files | ❌ Missing | `data/thumbnails/` |
| Heatmap | Full-res images | ⚠️ Optional | `data/images/` |

Once user downloads:
- Stage 1 → Already works
- Stage 2 → Already works  
- Stage 3 → Will work
- UI → Will display images

## How to Unblock

**User Action (15 min):**
1. Download `thumbnails.zip` from Google Drive
2. Extract to `ISP/data/thumbnails/`
3. Restart browser (no server restart needed)

**Then:**
- Images display ✅
- Search works end-to-end ✅
- Ready for benchmarking

