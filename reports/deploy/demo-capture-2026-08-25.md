# Demo capture — 2026-08-25

Verbatim output of every candidate supervisor-demo query, run against the
container proved in [smoke-2026-08-25.md](smoke-2026-08-25.md) (`isp-app-1`,
image `sha256:2664aa58…`, port 8000).

Captured during the day-one runtime window because after it closes the runtime
belongs to Part 1 and these queries cannot be re-run. A demo script written from
imagination is a demo that flops in front of a supervisor.

Capture script: `scripts/capture_demo.py` (added by this part; stdlib only, so
it never touches the project venv or triggers a CLIP download).

**The `/api/metrics` block at the end is in the old shape.** Part 2 replaced
`search.avg_ms` with nearest-rank p50/p95 split across `retrieval`, `rerank`,
`total` and `heatmap`, plus a `modes` counter, after this capture was taken. The
block below is preserved as it was recorded; a fresh run will not look like it.

## What to read out of this

1. **`retrieval` and `rerank` are identical on all 40 results.** The `(same)`
   marker on every line is stage 2 declining to reorder anything, eight times in
   a row. This is the evidence behind "stage 2 is a correctness pass".
2. **Heatmaps differ by query on both tested images**, by sha256 of the returned
   base64 — not by looking at them (standing rule 2).
3. **Do not quote the latency here as a deployment figure.** These 216–843 ms
   readings were taken while Part 1 was generating `eval/phrase_queries_v1.json`
   and Part 2 was working in the same tree, on a 4-core laptop. CLIP text
   encoding is CPU-bound, so a concurrent CLIP workload lands straight on the
   measurement. They are a worst-case bound under load, not a comparison against
   README's 39.6 ms host figure or its ~77 ms in-container figure, both taken on
   an idle machine. Standing rule 3. The first query is additionally cold at
   1 206 ms.

---

## Verbatim run

```
Target: http://localhost:8000
/api/stats: {"indexed_images": 5000, "gpu_available": false, "retrieval_model": "ViT-B/32", "rerank_model": "ViT-L/14"}
/api/health: {"status": "ok", "indexed_images": 5000}

## Demo queries (top_k=5)

### 'a red double decker bus'
wall=392.7ms  retrieval_ms=372.0  rerank_ms=0.5  total_ms=372.4  total_candidates=50  returned=5
  1. image_id=000000001584 retrieval=0.326 rerank=0.326 (same) /media/thumbnails/000000001584.jpg
  2. image_id=000000284725 retrieval=0.3258 rerank=0.3258 (same) /media/thumbnails/000000284725.jpg
  3. image_id=000000177893 retrieval=0.3219 rerank=0.3219 (same) /media/thumbnails/000000177893.jpg
  4. image_id=000000468124 retrieval=0.3081 rerank=0.3081 (same) /media/thumbnails/000000468124.jpg
  5. image_id=000000148508 retrieval=0.3076 rerank=0.3076 (same) /media/thumbnails/000000148508.jpg

### 'a man riding a skateboard'
wall=542.8ms  retrieval_ms=529.2  rerank_ms=0.4  total_ms=529.6  total_candidates=50  returned=5
  1. image_id=000000157365 retrieval=0.3273 rerank=0.3273 (same) /media/thumbnails/000000157365.jpg
  2. image_id=000000007977 retrieval=0.3223 rerank=0.3223 (same) /media/thumbnails/000000007977.jpg
  3. image_id=000000112110 retrieval=0.3199 rerank=0.3199 (same) /media/thumbnails/000000112110.jpg
  4. image_id=000000361506 retrieval=0.3187 rerank=0.3187 (same) /media/thumbnails/000000361506.jpg
  5. image_id=000000473118 retrieval=0.3181 rerank=0.3181 (same) /media/thumbnails/000000473118.jpg

### 'two dogs playing in the snow'
wall=234.3ms  retrieval_ms=216.3  rerank_ms=0.6  total_ms=216.8  total_candidates=50  returned=5
  1. image_id=000000512836 retrieval=0.2782 rerank=0.2782 (same) /media/thumbnails/000000512836.jpg
  2. image_id=000000109992 retrieval=0.2712 rerank=0.2712 (same) /media/thumbnails/000000109992.jpg
  3. image_id=000000080153 retrieval=0.2664 rerank=0.2664 (same) /media/thumbnails/000000080153.jpg
  4. image_id=000000117645 retrieval=0.2648 rerank=0.2648 (same) /media/thumbnails/000000117645.jpg
  5. image_id=000000431727 retrieval=0.2602 rerank=0.2602 (same) /media/thumbnails/000000431727.jpg

### 'a person holding an umbrella in the rain'
wall=443.9ms  retrieval_ms=427.0  rerank_ms=0.4  total_ms=427.5  total_candidates=50  returned=5
  1. image_id=000000402774 retrieval=0.3262 rerank=0.3262 (same) /media/thumbnails/000000402774.jpg
  2. image_id=000000360960 retrieval=0.316 rerank=0.316 (same) /media/thumbnails/000000360960.jpg
  3. image_id=000000121417 retrieval=0.3135 rerank=0.3135 (same) /media/thumbnails/000000121417.jpg
  4. image_id=000000032861 retrieval=0.31 rerank=0.31 (same) /media/thumbnails/000000032861.jpg
  5. image_id=000000212573 retrieval=0.3063 rerank=0.3063 (same) /media/thumbnails/000000212573.jpg

### 'birthday cake with lit candles'
wall=682.2ms  retrieval_ms=638.3  rerank_ms=0.6  total_ms=638.9  total_candidates=50  returned=5
  1. image_id=000000180101 retrieval=0.3107 rerank=0.3107 (same) /media/thumbnails/000000180101.jpg
  2. image_id=000000081738 retrieval=0.3049 rerank=0.3049 (same) /media/thumbnails/000000081738.jpg
  3. image_id=000000206579 retrieval=0.2958 rerank=0.2958 (same) /media/thumbnails/000000206579.jpg
  4. image_id=000000211825 retrieval=0.2926 rerank=0.2926 (same) /media/thumbnails/000000211825.jpg
  5. image_id=000000391722 retrieval=0.2882 rerank=0.2882 (same) /media/thumbnails/000000391722.jpg

### 'someone working on a laptop in a cafe'
wall=877.3ms  retrieval_ms=842.8  rerank_ms=7.0  total_ms=849.7  total_candidates=50  returned=5
  1. image_id=000000229659 retrieval=0.3179 rerank=0.3179 (same) /media/thumbnails/000000229659.jpg
  2. image_id=000000464476 retrieval=0.2946 rerank=0.2946 (same) /media/thumbnails/000000464476.jpg
  3. image_id=000000285047 retrieval=0.2795 rerank=0.2795 (same) /media/thumbnails/000000285047.jpg
  4. image_id=000000312421 retrieval=0.2678 rerank=0.2678 (same) /media/thumbnails/000000312421.jpg
  5. image_id=000000564336 retrieval=0.2628 rerank=0.2628 (same) /media/thumbnails/000000564336.jpg

### 'an empty road at sunset'
wall=636.7ms  retrieval_ms=615.2  rerank_ms=0.4  total_ms=615.6  total_candidates=50  returned=5
  1. image_id=000000273617 retrieval=0.2886 rerank=0.2886 (same) /media/thumbnails/000000273617.jpg
  2. image_id=000000008762 retrieval=0.2749 rerank=0.2749 (same) /media/thumbnails/000000008762.jpg
  3. image_id=000000453841 retrieval=0.2582 rerank=0.2582 (same) /media/thumbnails/000000453841.jpg
  4. image_id=000000476491 retrieval=0.2569 rerank=0.2569 (same) /media/thumbnails/000000476491.jpg
  5. image_id=000000258793 retrieval=0.256 rerank=0.256 (same) /media/thumbnails/000000258793.jpg

### 'a cat sitting inside a suitcase'
wall=408.6ms  retrieval_ms=392.0  rerank_ms=0.4  total_ms=392.4  total_candidates=50  returned=5
  1. image_id=000000432468 retrieval=0.3249 rerank=0.3249 (same) /media/thumbnails/000000432468.jpg
  2. image_id=000000084650 retrieval=0.3125 rerank=0.3125 (same) /media/thumbnails/000000084650.jpg
  3. image_id=000000443303 retrieval=0.3104 rerank=0.3104 (same) /media/thumbnails/000000443303.jpg
  4. image_id=000000375278 retrieval=0.3 rerank=0.3 (same) /media/thumbnails/000000375278.jpg
  5. image_id=000000440507 retrieval=0.2976 rerank=0.2976 (same) /media/thumbnails/000000440507.jpg

## Heatmap query-conditionality (byte-diff, standing rule 2)

### image_id=000000001584
  query A 'a red double decker bus': sha256=58a9b8fa451b72bced5b358ba270ccebda598fc3ba205e57e5fec3e0def7715e len=22852 3089ms
  query B 'the wheels of a bus': sha256=e25d7cc4b00d248a1cd20764e601e9ab097a020d195dd58f9d9eddf6aa088627 len=22124 972ms
  verdict: DIFFER (query-conditional)

### image_id=000000157365
  query A 'a man riding a skateboard': sha256=56943749933dfff50c0fc930f19b2136f5ce8ae747a82a42369ed6a218f392bd len=11936 725ms
  query B 'the sky above the skater': sha256=367d55136def6aea3bc52a82bc6d1d0ccb0b49c28f5190b5c4a44a1714982f16 len=12176 915ms
  verdict: DIFFER (query-conditional)

## /api/metrics after the run

{
  "search": {
    "count": 15,
    "avg_ms": 400.92776616414386
  },
  "heatmap": {
    "count": 4,
    "avg_ms": 1377.6193261146545
  }
}

```
