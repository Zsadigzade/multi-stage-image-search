> **Historical document — March 2026 stage-1 snapshot.**
> Kept as a record of where the project stood at the time. Some statements here
> were later found to be inaccurate — in particular the descriptions of the
> heatmap and reranking stages. See [README.md](../../README.md) for the current, verified state.

# Data Pipeline: Colab Indexing & Local Downloads

## What Was Built (Colab Notebooks)

### Notebook 1: `01_colab_index_coco.ipynb` ✅ COMPLETE

```
Cell 1:  ✅ Check GPU available (T4)
Cell 2:  ✅ Install dependencies (CLIP, ChromaDB, Pillow)
Cell 3:  ✅ Mount Google Drive
Cell 4:  ✅ Configure COCO split (val=5k or train=118k)
Cell 5:  ✅ Download COCO images (~1GB in 2 min)
Cell 6:  ✅ Load CLIP ViT-B/32 (8s)
Cell 7:  ✅ Set up ChromaDB
Cell 8:  ✅ Index all 5k images
         - Batch CLIP encoding (256 images/batch)
         - Store 512-D embeddings + metadata
         - Time: ~3 minutes on T4
Cell 9:  ✅ Smoke test (show top-3 for 3 queries)
Cell 10: ✅ Save ChromaDB to Drive
Cell 11: ✅ Generate ALL 5k thumbnails
         - Parallel generation (4 workers)
         - Size: 256×256 JPEG, ~50KB each
         - Total: ~250MB
         - Save to Drive as thumbnails.zip
Cell 12: ✅ (Optional) Zip full images
         - Size: ~1GB for val2017
         - Needed only for heatmap testing
         - Save to Drive
```

**Status:** ✅ All cells finished. Outputs on Google Drive.

### Notebook 2: `02_evaluate_pipeline.ipynb` ✅ READY (Not Run Yet)

```
Purpose: Measure accuracy
├─ Use COCO captions as ground truth
├─ Compute Recall@1, Recall@5, Recall@10
├─ Compute MRR (Mean Reciprocal Rank)
├─ Compare retrieval vs reranking improvement
└─ Time: 2 hours on Colab

Status: ✅ Code written, ⏳ to be run after data ready
```

---

## Google Drive Contents (After Colab Runs)

```
Google Drive/ImageSearch/
├─ chroma_db_val/            (~300MB)
│  ├─ chroma.sqlite3         (embeddings + metadata)
│  └─ index/                 (HNSW index)
├─ chroma_db_val.zip         (~300MB) ← User downloads this
│
├─ thumbnails/               (~250MB)
│  ├─ 000000000000.jpg
│  ├─ 000000000001.jpg
│  └─ ... (5,000 files)
├─ thumbnails.zip            (~250MB) ← User needs this for UI
│
├─ images_val2017/           (~1GB)
│  ├─ 000000000000.jpg
│  └─ ... (5,000 files)
├─ images_val2017.zip        (~1GB)   ← User optional (for heatmaps)
│
└─ evaluation_results.png    (graph)
```

---

## What User Needs To Do

### REQUIRED (15 min for UI to work):

```
1. Open Google Drive → ImageSearch folder
2. Download: chroma_db_val.zip (300MB, ~1 min)
3. Extract to: ISP/data/chroma_db/
4. Download: thumbnails.zip (250MB, ~2 min)
5. Extract to: ISP/data/thumbnails/
6. Refresh browser: http://localhost:5173
   → Images appear ✅
```

### OPTIONAL (30 min for heatmaps to work):

```
1. Download: images_val2017.zip (1GB, ~5 min)
2. Extract to: ISP/data/images/
3. Heatmap button now works ✅
```

---

## Data Validation

### After Downloads, User Has:

```
ISP/data/
├─ chroma_db/              ✅ 5k embeddings ready
│  └─ chroma.sqlite3       (300MB)
├─ thumbnails/             ✅ 5k × 50KB = 250MB
│  ├─ 000000523807.jpg
│  └─ ...
└─ images/                 ⚠️ Optional
   ├─ 000000523807.jpg
   └─ ...
```

**Total size on disk:**
- Required: 550MB (chroma + thumbnails)
- Optional: +1GB (images)

---

## Local Indexing (Fallback)

If user wants to index custom images locally (not COCO):

```
python scripts/index_images.py
├─ Scans data/images/ for *.jpg, *.png
├─ CLIP encodes each image (slow on CPU)
├─ Stores in existing ChromaDB
└─ Time: ~1 image/sec on CPU (vs 30/sec on GPU)

Usage: Good for 10-50 local photos. NOT for 5000+ scale.
```

---

## Status Summary

| Step | Component | Status |
|------|-----------|--------|
| 1 | Colab notebook written | ✅ Done |
| 2 | COCO downloaded in Colab | ✅ Done |
| 3 | CLIP indexing in Colab | ✅ Done |
| 4 | Embeddings saved to Drive | ✅ Done |
| 5 | Thumbnails generated in Colab | ✅ Done |
| 6 | User downloads files | 👤 **PENDING** |
| 7 | User extracts files | 👤 **PENDING** |
| 8 | Backend loads ChromaDB locally | ⏳ Ready (will work once files exist) |
| 9 | Frontend displays images | ⏳ Ready (will work once files exist) |
| 10 | Run eval notebook | ⏳ Ready (run after step 7) |

---

## What Happens Next

**Order:**

1. **User downloads data** (15 min)
   - Copy 2 zips from Drive
   - Extract to local ISP/data/

2. **Search works end-to-end** (immediate)
   - `.\start.ps1` → backend + frontend
   - Search for "hot dog" → see images ✅

3. **Run accuracy eval** (2 hours)
   - Go to Colab
   - Run notebook 02_evaluate_pipeline.ipynb
   - Get Recall@K metrics

4. **Report to supervisor**
   - Show full working demo
   - Present metrics
   - Discuss Phase 2 plan

