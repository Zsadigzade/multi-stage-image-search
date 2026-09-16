"""Ask two running deployments the same questions and diff the answers.

The container and the development venv do not run the same dependency stack. The
image pins torch and resolves everything else from backend/requirements.txt at build
time, so a rebuild months later ships whatever the ranges allow -- and transformers
is the loader for DINOv2, the model that produces both the query vectors and the
vectors baked into the index. A drift there does not crash anything; it moves the
answers by a little, silently, away from the numbers that were measured.

This compares what actually comes back over HTTP: the ranked ids and scores for a
text query, an image query and a saliency map's method and localisation flag. It
does NOT compare heatmap bytes, which differ legitimately with the JPEG encoder.

    python scripts/compare_deployments.py http://localhost:8000 http://localhost:8001
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

QUERIES = ["a red double decker bus", "a dog", "a plate of pizza on a table"]
SCORE_TOLERANCE = 5e-4


def _json(base: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Accept": "application/json"}
    if data:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def probe(base: str) -> dict:
    out: dict = {"text": {}, "image": {}, "heatmap": {}, "stats": {}}

    for query in QUERIES:
        body = _json(base, "/api/retrieve/text", {"query": query, "top_k": 10})
        out["text"][query] = [
            (r["image_id"], round(r["retrieval_score"], 4)) for r in body["results"]
        ]

    seed = out["text"][QUERIES[0]][0][0]
    similar = _json(base, f"/api/similar/{urllib.parse.quote(seed)}?top_k=10")
    out["image"][seed] = [
        (r["image_id"], round(r["retrieval_score"], 4)) for r in similar["results"]
    ]

    ref = similar.get("query_ref")
    target = similar["results"][0]["image_id"]
    drawn = _json(
        base,
        f"/api/images/{urllib.parse.quote(target)}/heatmap?query=&query_ref={urllib.parse.quote(ref)}",
    )
    out["heatmap"] = {
        "target": target,
        "method": drawn.get("method"),
        "model": drawn.get("model"),
        "localised": drawn.get("localised"),
    }

    stats = _json(base, "/api/stats")
    out["stats"] = {
        "indexed_images": stats.get("indexed_images"),
        "image_query_model": stats.get("image_query_model"),
        "image_query_space": stats.get("image_query_space"),
        "rerank_mode": stats.get("rerank_mode"),
        "text_localisation": bool((stats.get("heatmap") or {}).get("text", {}).get("localisation")),
        "image_localisation": bool(
            (stats.get("heatmap") or {}).get("image", {}).get("localisation")
        ),
        "score_anchors": bool(stats.get("score_anchors")),
    }
    return out


def _diff_ranking(name: str, a: list, b: list) -> list[str]:
    problems = []
    ids_a = [i for i, _ in a]
    ids_b = [i for i, _ in b]
    if ids_a != ids_b:
        problems.append(f"{name}: ranked ids differ\n    A {ids_a}\n    B {ids_b}")
        return problems
    for (image_id, sa), (_, sb) in zip(a, b, strict=True):
        if abs(sa - sb) > SCORE_TOLERANCE:
            problems.append(f"{name}: {image_id} scored {sa} vs {sb}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_a")
    parser.add_argument("base_b")
    args = parser.parse_args()

    print(f"A = {args.base_a}\nB = {args.base_b}\n")
    a, b = probe(args.base_a), probe(args.base_b)

    problems: list[str] = []
    for query in QUERIES:
        problems += _diff_ranking(f"text '{query}'", a["text"][query], b["text"][query])
    for seed in a["image"]:
        if seed not in b["image"]:
            problems.append(f"image query seed {seed} missing from B")
            continue
        problems += _diff_ranking(f"image query on {seed}", a["image"][seed], b["image"][seed])

    for key in ("method", "model", "localised"):
        if a["heatmap"].get(key) != b["heatmap"].get(key):
            problems.append(
                f"heatmap {key}: {a['heatmap'].get(key)!r} vs {b['heatmap'].get(key)!r}"
            )
    for key, value in a["stats"].items():
        if b["stats"].get(key) != value:
            problems.append(f"stats {key}: {value!r} vs {b['stats'].get(key)!r}")

    if problems:
        print(f"{len(problems)} difference(s):")
        for p in problems:
            print(f"  - {p}")
        print(
            "\nTwo deployments of one index disagreeing means their stacks are not the "
            "same. Pin what moved before quoting a measured number for either."
        )
        return 1

    print("No difference: same ranked ids, same scores to 4 dp, same reported state.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
