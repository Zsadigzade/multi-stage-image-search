#!/usr/bin/env python
"""
Prove a running deployment actually works, over HTTP, from outside.

    python scripts/smoke_deploy.py http://localhost:8000
    python scripts/smoke_deploy.py https://<user>-<space>.hf.space

This exists because "the container started" and "the search works" are different
claims, and this project has already been bitten once by the difference: the
heatmap code returned a plausible-looking image for months while silently
falling through to a fallback. So the checks here assert on behaviour that a
broken build cannot fake — that the index holds the expected number of images,
that a query returns the image a human would expect, and above all that two
different queries against the same image produce two different heatmaps.

Exit code 0 means every check passed. Anything else means do not claim it works.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

EXPECTED_INDEX_SIZE = 5000

# Queries chosen to be unambiguous in COCO val2017. The assertion is not "the
# right image comes first" — CLIP's R@1 is 30 %, so demanding that would make
# the smoke test flap. It is that the top result's caption-level subject is
# plausible, which we approximate by requiring a healthy similarity score.
PROBE_QUERIES = [
    "a red double decker bus",
    "a man riding a skateboard",
    "a plate of pizza on a table",
]

MIN_TOP_SCORE = 0.20
MAX_SEARCH_MS = 5000

# Result counts to probe. Exercises the caller-chosen top_k end to end, and the
# ceiling: the API rejects anything above 50 because stage 1 only retrieves that
# many candidates.
PROBE_TOP_K = [10, 24, 50]
MAX_TOP_K = 50


class SmokeFailure(Exception):
    pass


def _request(url: str, method: str = "GET", body: dict | None = None, timeout: int = 60):
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.headers, resp.read()


def _json(base: str, path: str, method: str = "GET", body: dict | None = None):
    status, _, raw = _request(base + path, method=method, body=body)
    if status != 200:
        raise SmokeFailure(f"{method} {path} returned {status}")
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def check_reachable(base: str, wait_seconds: int) -> None:
    """Poll health until the engine finishes loading, or give up loudly."""
    deadline = time.time() + wait_seconds
    last = ""
    while time.time() < deadline:
        try:
            status, _, raw = _request(base + "/api/health", timeout=10)
            if status == 200:
                print(f"  health responded after {wait_seconds - int(deadline - time.time())}s")
                return
            last = f"HTTP {status}"
        except Exception as exc:  # noqa: BLE001 — any failure means "not up yet"
            last = str(exc)
        time.sleep(2)
    raise SmokeFailure(f"never became reachable within {wait_seconds}s (last: {last})")


def check_index_size(base: str) -> None:
    body = _json(base, "/api/health")
    size = body.get("indexed_images")
    if size != EXPECTED_INDEX_SIZE:
        raise SmokeFailure(
            f"index holds {size} images, expected {EXPECTED_INDEX_SIZE}. "
            "The data baked into the image is not the measured corpus."
        )
    print(f"  index size {size}")


def check_spa(base: str) -> None:
    """The SPA must be served, and must not have swallowed the API routes."""
    status, headers, raw = _request(base + "/")
    if status != 200:
        raise SmokeFailure(f"GET / returned {status}; the frontend build is not being served")
    ctype = headers.get("content-type", "")
    if "text/html" not in ctype:
        raise SmokeFailure(f"GET / served {ctype}, expected text/html")
    text = raw.decode("utf-8", "replace")
    if '<div id="root"' not in text and "<div id=root" not in text:
        raise SmokeFailure("GET / returned HTML without the React root element")

    # If the "/" mount were registered before the API routes it would answer
    # everything, and /api/health would be a 200 full of index.html.
    _, headers, _ = _request(base + "/api/health")
    if "text/html" in headers.get("content-type", ""):
        raise SmokeFailure("/api/health served HTML — the SPA mount is shadowing the API")
    print("  SPA served at / and not shadowing /api")


def check_text_search(base: str) -> list[dict]:
    """Run the probe queries and keep the results for the heatmap checks."""
    kept: list[dict] = []
    for query, requested in zip(PROBE_QUERIES, PROBE_TOP_K, strict=True):
        body = _json(base, "/api/search/text", "POST", {"query": query, "top_k": requested})
        results = body.get("results", [])
        if len(results) != requested:
            raise SmokeFailure(
                f"'{query}' asked for {requested} results and got {len(results)}; "
                "top_k is not being honoured"
            )

        top = results[0]
        if top["retrieval_score"] < MIN_TOP_SCORE:
            raise SmokeFailure(
                f"'{query}' top score {top['retrieval_score']:.3f} < {MIN_TOP_SCORE}; "
                "the index is probably not in the embedding space the query is encoded in"
            )

        scores = [r["retrieval_score"] for r in results]
        if scores != sorted(scores, reverse=True):
            raise SmokeFailure(f"'{query}' returned results out of score order")

        if body["total_ms"] > MAX_SEARCH_MS:
            raise SmokeFailure(f"'{query}' took {body['total_ms']:.0f} ms")

        print(
            f"  '{query}' (top_k={requested}) -> {len(results)} results, "
            f"{top['filename']} score {top['retrieval_score']:.3f}, "
            f"{body['total_ms']:.0f} ms"
        )
        kept.append({"query": query, "top": top})
    return kept


def check_top_k_default_and_ceiling(base: str) -> None:
    """Omitting top_k must still return results; exceeding the cap must not."""
    body = _json(base, "/api/search/text", "POST", {"query": "a dog"})
    default_count = len(body.get("results", []))
    if default_count < 1:
        raise SmokeFailure("a request without top_k returned no results")
    print(f"  no top_k -> server default of {default_count} results")

    try:
        _json(base, "/api/search/text", "POST", {"query": "a dog", "top_k": MAX_TOP_K + 1})
    except urllib.error.HTTPError as exc:
        if exc.code != 422:
            raise SmokeFailure(
                f"top_k={MAX_TOP_K + 1} returned HTTP {exc.code}, expected 422"
            ) from exc
        print(f"  top_k={MAX_TOP_K + 1} rejected with 422")
        return
    raise SmokeFailure(f"top_k={MAX_TOP_K + 1} was accepted; the pipeline cannot supply that many")


def check_similar(base: str, results: list[dict]) -> None:
    """
    /api/similar/{id} answers from the stored embedding, so it must return a
    full page of *other* images.

    The count assertion is the one that matters. The query image is always its
    own nearest neighbour at cosine 1.0 and has to be dropped; dropping it after
    truncation instead of before returns 4 results for a request of 5, and
    nothing else in the response would say so.
    """
    image_id = results[0]["top"]["image_id"]
    want = 5

    body = _json(base, f"/api/similar/{urllib.parse.quote(image_id)}?top_k={want}")
    got = body.get("results", [])
    if len(got) != want:
        raise SmokeFailure(
            f"similar/{image_id}?top_k={want} returned {len(got)} results, expected {want}"
        )
    returned_ids = [r["image_id"] for r in got]
    if image_id in returned_ids:
        raise SmokeFailure(f"similar/{image_id} returned the query image among its own results")
    print(f"  similar/{image_id} -> {want} results, query image excluded")

    try:
        _json(base, "/api/similar/definitely-not-an-id")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise SmokeFailure(f"unknown id returned HTTP {exc.code}, expected 404") from exc
        print("  unknown id rejected with 404")
    else:
        raise SmokeFailure("an unknown image id was accepted")

    try:
        _json(base, f"/api/similar/{urllib.parse.quote(image_id)}?top_k=5000")
    except urllib.error.HTTPError as exc:
        if exc.code != 422:
            raise SmokeFailure(f"top_k=5000 returned HTTP {exc.code}, expected 422") from exc
        print("  top_k=5000 rejected with 422")
    else:
        raise SmokeFailure("top_k=5000 was accepted; the pipeline cannot supply that many")


def check_media(base: str, results: list[dict]) -> None:
    """Every URL the API hands the browser must resolve to real bytes."""
    for entry in results:
        for field in ("thumbnail_url", "full_url"):
            url = entry["top"][field]
            status, headers, raw = _request(base + url)
            if status != 200:
                raise SmokeFailure(f"{field} {url} returned {status}")
            if not raw:
                raise SmokeFailure(f"{field} {url} returned an empty body")
            if "image" not in headers.get("content-type", ""):
                raise SmokeFailure(
                    f"{field} {url} served {headers.get('content-type')}, expected an image"
                )
    print(f"  {len(results) * 2} media URLs all resolve to images")


def check_heatmaps_are_query_conditional(base: str, results: list[dict]) -> None:
    """
    The load-bearing check.

    A heatmap that ignores its query still renders a pretty overlay, which is
    exactly how the original bug survived review. Byte-comparing the map for two
    unrelated queries on the *same* image is what catches it.
    """
    entry = results[0]
    image_id = entry["top"]["image_id"]
    query_a = entry["query"]
    query_b = "a snow covered mountain at night"

    def heatmap(q: str) -> bytes:
        path = f"/api/images/{image_id}/heatmap?query={urllib.parse.quote(q)}"
        body = _json(base, path)
        b64 = body.get("heatmap_base64")
        if not b64:
            raise SmokeFailure(f"heatmap for '{q}' had no image payload")
        return base64.b64decode(b64)

    a = heatmap(query_a)
    b = heatmap(query_b)

    if len(a) < 1000:
        raise SmokeFailure(f"heatmap payload is {len(a)} bytes — too small to be a real overlay")

    digest_a = hashlib.sha256(a).hexdigest()[:12]
    digest_b = hashlib.sha256(b).hexdigest()[:12]
    if digest_a == digest_b:
        raise SmokeFailure(
            f"heatmaps for '{query_a}' and '{query_b}' are byte-identical ({digest_a}). "
            "The map is not conditioned on the query — the explainability claim is false."
        )
    print(f"  heatmaps differ by query: {digest_a} vs {digest_b} on image {image_id}")


def check_rate_limit(base: str) -> None:
    """
    The public deployment must refuse a heatmap flood rather than queue it.

    Skipped rather than failed when the limiter is off, because a local run may
    legitimately disable it.
    """
    image_id = None
    body = _json(base, "/api/search/text", "POST", {"query": "a dog", "top_k": 1})
    if body["results"]:
        image_id = body["results"][0]["image_id"]
    if image_id is None:
        raise SmokeFailure("could not obtain an image id to probe the rate limiter")

    saw_429 = False
    for _ in range(25):
        try:
            status, _, _ = _request(base + f"/api/images/{image_id}/heatmap?query=probe")
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                saw_429 = True
                break
            raise SmokeFailure(f"heatmap flood returned HTTP {exc.code}") from exc
    if saw_429:
        print("  rate limiter refused a heatmap flood with 429")
    else:
        print("  NOTE: no 429 after 25 heatmap calls — limiter disabled or set very high")


# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="e.g. http://localhost:8000")
    parser.add_argument(
        "--wait",
        type=int,
        default=180,
        help="seconds to wait for the service to become reachable (default: 180)",
    )
    parser.add_argument(
        "--skip-rate-limit",
        action="store_true",
        help="skip the flood probe (it deliberately trips the limiter)",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    print(f"Smoke testing {base}\n")

    checks = [
        ("reachable", lambda: check_reachable(base, args.wait)),
        ("index size", lambda: check_index_size(base)),
        ("SPA", lambda: check_spa(base)),
    ]

    failures: list[str] = []
    results: list[dict] = []

    for name, fn in checks:
        print(f"[{name}]")
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{name}: {exc}")
            print(f"  FAIL: {exc}")

    print("[text search]")
    try:
        results = check_text_search(base)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"text search: {exc}")
        print(f"  FAIL: {exc}")

    if results:
        for name, fn in (
            ("top_k default and ceiling", lambda: check_top_k_default_and_ceiling(base)),
            ("similar", lambda: check_similar(base, results)),
            ("media", lambda: check_media(base, results)),
            ("heatmaps", lambda: check_heatmaps_are_query_conditional(base, results)),
        ):
            print(f"[{name}]")
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{name}: {exc}")
                print(f"  FAIL: {exc}")

        if not args.skip_rate_limit:
            print("[rate limit]")
            try:
                check_rate_limit(base)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"rate limit: {exc}")
                print(f"  FAIL: {exc}")

    print()
    if failures:
        print(f"SMOKE TEST FAILED - {len(failures)} check(s):")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(
        "SMOKE TEST PASSED - the deployment serves the SPA, searches the "
        f"{EXPECTED_INDEX_SIZE}-image index, and its heatmaps respond to the query."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
