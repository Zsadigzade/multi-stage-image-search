# Next Actions: From Stage 1 to Stage 2

> **Historical plan — written 2026-03-30.** Several items here are done and several
> assumptions turned out to be wrong (the heatmap and reranking stages did not work as
> described). The current roadmap and verified status live in [README.md](README.md).
>
> In particular, "Action 3" below is wrong: the files that ended up in `data/images/`
> were not 200 KB full-resolution originals but byte-identical copies of the 256 px
> thumbnails. That directory was removed on 2026-08-25 and the API now falls back to
> the thumbnail wherever a full-resolution copy is absent.

**Current State:** Foundation complete, system fully operational (verified 2026-03-30)
**Next Phase:** Accuracy measurement + performance optimization

---

## Immediate Actions (Today - 30 min)

### Action 1: Launch and test the system
```powershell
# PowerShell, from ISP/ directory
.\start.ps1
```

**What to verify:**
- [ ] Backend starts successfully (no errors in console)
- [ ] Frontend opens at http://localhost:5173
- [ ] Search bar becomes interactive
- [ ] Text search works ("try 'a dog playing'")
- [ ] Images load in results (thumbnails visible)
- [ ] Scores display correctly

**If something fails:**
- Check `reports/stage1_foundation/READY_TO_LAUNCH.md` troubleshooting section
- Verify `data/thumbnails/` has files: `ls data/thumbnails/ | wc -l` (should be 5001)
- Verify `data/chroma_db/` exists and has data: `ls data/chroma_db/` (should have multiple directories)

---

## Stage 2 Setup (1-2 hours total work)

### Action 2: Prepare to run evaluation notebook
**Goal:** Get accuracy metrics (Recall@K, MRR) for supervisor report

**Steps:**
1. Open Google Colab (same one you used for indexing)
2. Navigate to `notebooks/02_evaluate_pipeline.ipynb`
3. Set up evaluation cells (don't change code, just run in order)

**What you'll get:**
- Recall@1, Recall@5, Recall@10 (measures how often ground truth in top-K results)
- Mean Reciprocal Rank (MRR) (average ranking position of first relevant result)
- Sample queries with results visualized

**Timeline:**
- ~5 minutes to set up (run 4 cells)
- ~20 minutes to execute (depends on GPU availability)
- Screenshots for report: 5 minutes

**Expected outcome:**
```
COCO val2017 semantic search evaluation:
Recall@1:   ~40-50%
Recall@5:   ~65-75%
Recall@10:  ~80-90%
MRR:        ~0.55-0.65
```

### Action 3: Optional - Download full resolution images for heatmap testing
**Goal:** Validate attention visualization works end-to-end

**Steps:**
1. Go to your Colab notebook (01_colab_index_coco.ipynb)
2. Run Cell 12 (generates `images_val2017.zip`)
3. Download from Google Drive → `ISP/data/images/`

**What you'll get:**
- Full 200KB images (vs 50KB thumbnails)
- Ability to test heatmap visualization

**Timeline:**
- ~30 minutes (includes Colab execution time + download)
- Optional (not needed for supervisor report unless showing heatmaps)

---

## Stage 2 Development Work (3-5 days)

### Task 1: Document accuracy results
**Deliverable:** `ACCURACY_METRICS.md` showing Recall@K and MRR

**What to include:**
- Table of results (Recall@1/5/10, MRR)
- Sample queries + top-10 results with scores
- Analysis: which domains work well (dogs, people, vehicles, etc.)
- Known limitations (what queries fail)

**Time estimate:** 2 hours (running notebook + writing report)

### Task 2: Optimize reranking performance (optional)
**Objective:** Get reranking latency below 50ms (currently 38.9ms on this machine)

**Investigation steps:**
1. Profile with 10k images (edit `backend/.env` → RETRIEVAL_TOP_K=100 for more candidates)
2. Check if reranking is CPU-bound or I/O-bound
3. Consider approximate nearest neighbor search (e.g., FAISS) if bottleneck

**Time estimate:** 1-2 days (includes benchmarking + optional FAISS integration)

### Task 3: Add heatmap examples (optional)
**Objective:** Show visual explanations for 5 diverse queries

**Steps:**
1. Pick 5 different query types (e.g., "dog", "car", "person eating", "indoor scene", "forest")
2. For top-3 results of each, generate heatmaps
3. Save as PNG images with overlays
4. Create visual report (browser screenshots + heatmap PNGs)

**Time estimate:** 2-3 hours (if full-res images downloaded)

### Task 4: Write unit tests
**Objective:** Ensure edge cases handled gracefully

**What to test:**
- Empty search query
- Uploading invalid image formats
- Missing ChromaDB entries
- Network timeouts
- Large batch queries

**Time estimate:** 1-2 days (includes test file writing + integration)

---

## Supervisor Presentation

### Before presenting, ensure you have:

- [ ] **Live Demo Screenshot**
  - Open localhost:5173
  - Perform text search ("a dog playing")
  - Show 10 results with thumbnails and scores
  - Screenshot or video recording

- [ ] **Performance Metrics**
  - Create chart: Latency breakdown (128ms retrieval + 38ms reranking)
  - Create chart: Recall@K results (from notebook)
  - Create table: Accuracy by query type

- [ ] **Architecture Diagram**
  - Use content from `01_ARCHITECTURE.md`
  - Show 3-stage pipeline with timing
  - Include dataset sizing (5k → 118k scaling plan)

- [ ] **Heatmap Examples** (optional but impressive)
  - 3-5 queries with side-by-side original + attention overlay
  - Explain what model is "looking at" for each query

- [ ] **Code Status Summary**
  - Show breakdown: 950 lines backend, 650 lines frontend
  - Show what's working vs what's deferred

---

## Quick Reference: File Locations

**Key directories:**
```
ISP/
├── reports/
│   ├── stage1_foundation/          ← All Stage 1 docs + launch guide
│   └── SUPERVISOR_REPORT_STAGE1.md ← Main report for presentation
├── backend/                         ← All search logic (working)
├── frontend/                        ← React UI (working)
├── notebooks/                       ← Colab integration
│   ├── 01_colab_index_coco.ipynb   ← Data preparation
│   └── 02_evaluate_pipeline.ipynb  ← Accuracy metrics
└── data/
    ├── chroma_db/       ← Embeddings (verified)
    ├── thumbnails/      ← Images for UI (verified)
    └── images/          ← Optional full-res
```

**Command reference:**
```bash
# Launch system
.\start.ps1

# Check data sizes
du -sh data/*

# Count thumbnails
ls data/thumbnails | wc -l

# Test backend search manually
cd backend
python -c "from search_engine import SearchEngine; import asyncio; ..."
```

---

## Blockers / Issues to Watch

1. **Port conflicts:** If :8000 or :5173 in use, check `READY_TO_LAUNCH.md` troubleshooting
2. **Missing images:** Verify `data/thumbnails/` has 5001 files before launching
3. **Colab timeout:** If running eval notebook, it might disconnect (made cells self-contained, just re-run)
4. **Large dataset scaling:** Plan for 118k images by running eval on 10k subset first

---

## Stage 2 Success Criteria

✅ **Complete when:**
- [ ] Accuracy metrics measured and documented (Recall@K, MRR)
- [ ] Performance analysis completed (latency by operation)
- [ ] Unit tests passing (edge cases covered)
- [ ] Supervisor presentation ready (demo + metrics + architecture)
- [ ] Optional: Heatmap visualization validated

✅ **Ready for Stage 3 when:**
- All success criteria met
- Supervisor approves approach
- Decision made: scale to full dataset or refactor architecture?

---

## Estimated Timeline

**Stage 2 Overview:**
- **Weeks 1-2:** Run evaluation notebook (quick) + optimize if needed (if time permits)
- **Week 2-3:** Write tests + polish documentation
- **Week 3:** Supervisor presentation + decision on Stage 3

**Total effort:** 3-5 days (1-2 hours per day + async Colab notebook execution)

---

**Next step:** Launch with `.\start.ps1` and verify everything works! 🚀
