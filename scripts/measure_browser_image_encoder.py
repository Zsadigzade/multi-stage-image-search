#!/usr/bin/env python
"""Measure the browser's DINOv2 against the backend's, under
reports/metrics/BROWSER_IMAGE_ENCODER_PROTOCOL.md.

    prepare  write what the backend answers for the 200 queries into the local site
    receive  accept the browser harness's raw results over HTTP
    score    apply the rule to them and write the run JSON
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = "Xenova/dinov2-base"
ARMS = ["quantized", "fp16", "fp32"]
QUERIES = 200
MAP_PAIRS = 50
SEED = 42
CHECK = ROOT / "data" / "pages" / "check"
EXPECTED = CHECK / "dinov2-expected.json"
RESULTS = CHECK / "dinov2-browser-results.json"
RUN = ROOT / "reports" / "metrics" / "runs" / "browser-image-encoder.json"


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rank(query: np.ndarray, vectors: np.ndarray, ids: list[str], exclude: str, k: int = 10):
    scores = vectors @ query
    order = [ids[i] for i in np.argsort(-scores, kind="stable") if ids[i] != exclude]
    return order[:k]


def prepare() -> int:
    from models.dino_encoder import DinoEncoder
    from PIL import Image

    manifest = json.loads((ROOT / "data" / "pages" / "index" / "manifest.json").read_text())
    ids, filenames = manifest["ids"], manifest["filenames"]
    stored = np.fromfile(ROOT / "data" / "pages" / "index" / "dinov2.f32", dtype="<f4")
    stored = stored.reshape(len(ids), manifest["image_dim"])
    row = {image_id: i for i, image_id in enumerate(ids)}
    thumbs = ROOT / "data" / "thumbnails"

    queries = random.Random(SEED).sample(ids, QUERIES)
    encoder = DinoEncoder()
    picture = {}

    def load(image_id: str):
        if image_id not in picture:
            picture[image_id] = Image.open(thumbs / filenames[row[image_id]]).convert("RGB")
        return picture[image_id]

    embeddings = encoder.encode_images_batch([load(q) for q in queries], batch_size=16)
    rows, maps = [], []
    for n, (query, embedding) in enumerate(zip(queries, embeddings, strict=True)):
        top = rank(embedding, stored, ids, exclude=query)
        rows.append(
            {
                "id": query,
                "filename": filenames[row[query]],
                "top10": top,
                "embedding": embedding.astype(float).round(7).tolist(),
                "stored_cosine": float(stored[row[query]] @ embedding),
            }
        )
        if n < MAP_PAIRS:
            result = top[0]
            saliency = encoder.patch_similarity(load(result), embedding)
            maps.append(
                {
                    "query": query,
                    "result": result,
                    "result_filename": filenames[row[result]],
                    "map": saliency.astype(float).round(7).tolist(),
                }
            )

    CHECK.mkdir(parents=True, exist_ok=True)
    payload = {"repo": REPO, "arms": ARMS, "queries": rows, "maps": maps}
    EXPECTED.write_text(json.dumps(payload), encoding="utf-8")
    drift = [r["stored_cosine"] for r in rows]
    print(f"wrote {EXPECTED}: {len(rows)} queries, {len(maps)} maps")
    print(f"baseline vs stored vectors: min cosine {min(drift):.5f}, median {np.median(drift):.5f}")
    return 0


class _Receiver(http.server.BaseHTTPRequestHandler):
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "http://localhost:4173")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        arm = json.loads(body)["arm"]
        existing = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        existing[arm] = json.loads(body)
        RESULTS.write_text(json.dumps(existing), encoding="utf-8")
        print(f"received {arm}: {len(body)} bytes", flush=True)
        self.send_response(200)
        self._cors()
        self.end_headers()


def receive() -> int:
    print("listening on http://localhost:8765", flush=True)
    http.server.HTTPServer(("localhost", 8765), _Receiver).serve_forever()
    return 0


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def score() -> int:
    expected = json.loads(EXPECTED.read_text())
    results = json.loads(RESULTS.read_text())
    report = {}
    for arm in ARMS:
        got = results[arm]
        top1, overlap, cosines = [], [], []
        for q, b in zip(expected["queries"], got["queries"], strict=True):
            assert q["id"] == b["id"], (q["id"], b["id"])
            top1.append(q["top10"][0] == b["top10"][0])
            overlap.append(len(set(q["top10"]) & set(b["top10"])) / 10)
            cosines.append(float(_unit(np.array(q["embedding"])) @ _unit(np.array(b["embedding"]))))
        correlations, peaks = [], []
        for m, b in zip(expected["maps"], got["maps"], strict=True):
            assert (m["query"], m["result"]) == (b["query"], b["result"])
            ours, theirs = np.array(m["map"]), np.array(b["map"])
            correlations.append(pearson(ours, theirs))
            peaks.append(int(np.argmax(ours)) == int(np.argmax(theirs)))
        report[arm] = {
            "top1_agreement": float(np.mean(top1)),
            "top10_overlap": float(np.mean(overlap)),
            "embedding_cosine_min": float(np.min(cosines)),
            "embedding_cosine_median": float(np.median(cosines)),
            "map_pearson_median": float(np.median(correlations)),
            "map_peak_agreement": float(np.mean(peaks)),
            "ms_per_image": got.get("ms_per_image"),
        }
        print(arm, report[arm])

    port_ok = report["fp32"]["top10_overlap"] >= 0.95
    search = next(
        (
            a
            for a in ARMS
            if port_ok
            and report[a]["top1_agreement"] >= 0.95
            and report[a]["top10_overlap"] >= 0.95
        ),
        None,
    )
    heatmap = (
        search
        if search
        and report[search]["map_pearson_median"] >= 0.98
        and report[search]["map_peak_agreement"] >= 0.90
        else None
    )
    drift = [q["stored_cosine"] for q in expected["queries"]]
    payload = {
        "protocol": "reports/metrics/BROWSER_IMAGE_ENCODER_PROTOCOL.md",
        "repo": REPO,
        "library": "@huggingface/transformers 3.8.1, wasm",
        "seed": SEED,
        "queries": len(expected["queries"]),
        "map_pairs": len(expected["maps"]),
        "baseline_vs_stored_cosine": {"min": min(drift), "median": float(np.median(drift))},
        "results": report,
        "adopted": {"search": search, "heatmap": heatmap},
    }
    RUN.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("adopted:", payload["adopted"])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "receive", "score"])
    return {"prepare": prepare, "receive": receive, "score": score}[parser.parse_args().step]()


if __name__ == "__main__":
    sys.exit(main())
