#!/usr/bin/env python
"""
Capture demo-script evidence from a running deployment, over HTTP.

Records what the candidate supervisor-demo queries actually return, and proves
the heatmap is query-conditional by byte-diffing two different queries against
the same image. Stdlib only, so it does not touch the project venv.

    python capture_demo.py http://localhost:8000 > out.md
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request

# Candidate demo queries. Chosen to walk a supervisor from "obvious" to
# "compositional" to "abstract", which is the argument the demo has to make:
# CLIP is not keyword matching.
DEMO_QUERIES = [
    "a red double decker bus",
    "a man riding a skateboard",
    "two dogs playing in the snow",
    "a person holding an umbrella in the rain",
    "birthday cake with lit candles",
    "someone working on a laptop in a cafe",
    "an empty road at sunset",
    "a cat sitting inside a suitcase",
]

# Two queries pointed at the same image. If the overlays hash the same, the
# heatmap ignores its query -- the exact regression this project shipped for
# months.
HEATMAP_PAIRS = [
    ("a red double decker bus", "the wheels of a bus"),
    ("a man riding a skateboard", "the sky above the skater"),
]


def post(base: str, path: str, body: dict) -> tuple[dict, float]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = json.loads(r.read())
    return payload, (time.perf_counter() - t0) * 1000


def get(base: str, path: str) -> tuple[dict, float]:
    req = urllib.request.Request(base + path, headers={"Accept": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = json.loads(r.read())
    return payload, (time.perf_counter() - t0) * 1000


def main() -> int:
    base = sys.argv[1].rstrip("/")

    print(f"Target: {base}")
    stats, _ = get(base, "/api/stats")
    print(f"/api/stats: {json.dumps(stats)}")
    health, _ = get(base, "/api/health")
    print(f"/api/health: {json.dumps(health)}")
    print()

    print("## Demo queries (top_k=5)")
    print()
    for q in DEMO_QUERIES:
        resp, wall_ms = post(base, "/api/search/text", {"query": q, "top_k": 5})
        results = resp.get("results", [])
        print(f"### {q!r}")
        print(
            f"wall={wall_ms:.1f}ms  retrieval_ms={resp.get('retrieval_ms')}  "
            f"rerank_ms={resp.get('rerank_ms')}  total_ms={resp.get('total_ms')}  "
            f"total_candidates={resp.get('total_candidates')}  "
            f"returned={len(results)}"
        )
        for i, r in enumerate(results, 1):
            same = "same" if r.get("retrieval_score") == r.get("rerank_score") else "MOVED"
            print(
                f"  {i}. image_id={r.get('image_id')} retrieval={r.get('retrieval_score')} "
                f"rerank={r.get('rerank_score')} ({same}) {r.get('thumbnail_url')}"
            )
        print()

    print("## Heatmap query-conditionality (byte-diff, standing rule 2)")
    print()
    for qa, qb in HEATMAP_PAIRS:
        resp, _ = post(base, "/api/search/text", {"query": qa, "top_k": 1})
        results = resp.get("results", [])
        if not results:
            print(f"- {qa!r}: no results, skipped")
            continue
        image_id = results[0]["image_id"]
        hashes = {}
        for q in (qa, qb):
            url = (
                f"/api/images/{urllib.parse.quote(image_id)}/heatmap?query={urllib.parse.quote(q)}"
            )
            hm, ms = get(base, url)
            b64 = hm["heatmap_base64"]
            hashes[q] = (hashlib.sha256(b64.encode()).hexdigest(), len(b64), ms)
        (ha, la, ma), (hb, lb, mb) = hashes[qa], hashes[qb]
        verdict = "DIFFER (query-conditional)" if ha != hb else "IDENTICAL -- QUERY IGNORED"
        print(f"### image_id={image_id}")
        print(f"  query A {qa!r}: sha256={ha} len={la} {ma:.0f}ms")
        print(f"  query B {qb!r}: sha256={hb} len={lb} {mb:.0f}ms")
        print(f"  verdict: {verdict}")
        print()

    print("## /api/metrics after the run")
    metrics, _ = get(base, "/api/metrics")
    print("```json")
    print(json.dumps(metrics, indent=2))
    print("```")
    return 0


if __name__ == "__main__":
    import urllib.parse  # noqa: E402  (used above)

    sys.exit(main())
