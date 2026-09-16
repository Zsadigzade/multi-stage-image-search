#!/usr/bin/env python

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

EXPECTED_INDEX_SIZE = 5000

PROBE_QUERIES = [
    "a red double decker bus",
    "a man riding a skateboard",
    "a plate of pizza on a table",
]

IMAGE_HEATMAP_METHOD = "dinov2-patch-similarity"

MIN_TOP_SCORE = 0.20
MAX_SEARCH_MS = 5000

PROBE_TOP_K = [10, 24, 50]
MAX_TOP_K = 50


HEAVY_PER_MIN = 30

HEAVY_BURST = 10

# The probe has to be concurrent. One heatmap call costs about two seconds, so a
# sequential flood never outruns a bucket refilling at 30/min - the check would
# pass whether the limiter existed or not.
HEAVY_FLOOD = HEAVY_BURST * 4

# The flood's own timeout. Refusals and 404s both return immediately, so this only
# has to cover the connection itself.
HEAVY_FLOOD_TIMEOUT_S = 60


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


def check_reachable(base: str, wait_seconds: int) -> None:
    deadline = time.time() + wait_seconds
    last = ""
    while time.time() < deadline:
        try:
            status, _, raw = _request(base + "/api/health", timeout=10)
            if status == 200:
                print(f"  health responded after {wait_seconds - int(deadline - time.time())}s")
                return
            last = f"HTTP {status}"
        except Exception as exc:  # noqa: BLE001 (any error just means not up yet)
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
    status, headers, raw = _request(base + "/")
    if status != 200:
        raise SmokeFailure(f"GET / returned {status}; the frontend build is not being served")
    ctype = headers.get("content-type", "")
    if "text/html" not in ctype:
        raise SmokeFailure(f"GET / served {ctype}, expected text/html")
    text = raw.decode("utf-8", "replace")
    if '<div id="root"' not in text and "<div id=root" not in text:
        raise SmokeFailure("GET / returned HTML without the React root element")

    _, headers, _ = _request(base + "/api/health")
    if "text/html" in headers.get("content-type", ""):
        raise SmokeFailure("/api/health returned HTML, so the frontend is covering the API")
    print("  SPA served at / and not shadowing /api")


def check_text_search(base: str) -> list[dict]:
    kept: list[dict] = []
    for query, requested in zip(PROBE_QUERIES, PROBE_TOP_K, strict=True):
        body = _json(base, "/api/retrieve/text", "POST", {"query": query, "top_k": requested})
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

        # The ranking is by rerank_score. retrieval_score only follows it when stage 2
        # is exact cosine; under ViT-L/14 it is a different space and a different order.
        scores = [r["rerank_score"] for r in results]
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
    body = _json(base, "/api/retrieve/text", "POST", {"query": "a dog"})
    default_count = len(body.get("results", []))
    if default_count < 1:
        raise SmokeFailure("a request without top_k returned no results")
    print(f"  no top_k -> server default of {default_count} results")

    try:
        _json(base, "/api/retrieve/text", "POST", {"query": "a dog", "top_k": MAX_TOP_K + 1})
    except urllib.error.HTTPError as exc:
        if exc.code != 422:
            raise SmokeFailure(
                f"top_k={MAX_TOP_K + 1} returned HTTP {exc.code}, expected 422"
            ) from exc
        print(f"  top_k={MAX_TOP_K + 1} rejected with 422")
        return
    raise SmokeFailure(f"top_k={MAX_TOP_K + 1} was accepted; the pipeline cannot supply that many")


def check_similar(base: str, results: list[dict]) -> None:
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
        raise SmokeFailure(f"heatmap is only {len(a)} bytes, too small to be a real image")

    digest_a = hashlib.sha256(a).hexdigest()[:12]
    digest_b = hashlib.sha256(b).hexdigest()[:12]
    if digest_a == digest_b:
        raise SmokeFailure(
            f"heatmaps for '{query_a}' and '{query_b}' are byte-identical ({digest_a}). "
            "The heatmap does not depend on the query, so it explains nothing."
        )
    print(f"  heatmaps differ by query: {digest_a} vs {digest_b} on image {image_id}")


def check_image_query_heatmap(base: str, results: list[dict]) -> None:
    """An image query has to get a map drawn by the model that ranked it.

    The byte-diff above only ever exercised the text path. `heatmapQueryFor` returned
    null for every other mode for months, so the image path served no map at all and
    nothing outside the browser noticed. This asks for one over HTTP and reads back
    which model drew it.
    """
    query_image_id = results[0]["top"]["image_id"]

    body = _json(base, f"/api/similar/{urllib.parse.quote(query_image_id)}?top_k=3")
    ref = body.get("query_ref")
    if not ref:
        raise SmokeFailure(
            "an image search returned no query_ref, so its result cannot be explained "
            "in the space that ranked it"
        )
    hits = body.get("results", [])
    if not hits:
        raise SmokeFailure("an image search returned no results to explain")

    target = hits[0]["image_id"]
    path = f"/api/images/{urllib.parse.quote(target)}/heatmap?query="
    drawn = _json(base, f"{path}&query_ref={urllib.parse.quote(ref)}")

    if drawn.get("method") != IMAGE_HEATMAP_METHOD:
        raise SmokeFailure(
            f"an image query's map was drawn by '{drawn.get('method')}', expected "
            f"'{IMAGE_HEATMAP_METHOD}'. The result was ranked in one space and "
            "explained in another."
        )
    if not drawn.get("localised"):
        raise SmokeFailure(
            f"the image-query map was refused as uninformative ({drawn.get('reason')}), "
            "so the user is served a plain photograph"
        )
    if not drawn.get("heatmap_base64"):
        raise SmokeFailure("the image-query map had no image payload")

    without_ref = _json(base, f"{path}dog")
    if without_ref.get("method") == IMAGE_HEATMAP_METHOD:
        raise SmokeFailure("a text query was answered by the image model")
    if without_ref.get("heatmap_base64") == drawn.get("heatmap_base64"):
        raise SmokeFailure(
            "the map is identical with and without a query image, so the query image "
            "is not reaching the renderer"
        )

    print(
        f"  image query on {target} drawn by {drawn.get('model')} "
        f"({drawn.get('method')}), and a text query on the same image is not"
    )


def check_rate_limit(base: str) -> None:
    """Flood the heavy budget on a path that costs the server nothing to refuse.

    The limiter classifies by path shape, before routing, so an image id that is not
    in the index is 'heavy' exactly as a real one is -- and answers 404 in
    milliseconds instead of rendering for two seconds.

    That matters, and it is the second time this probe has been wrong. It began
    sequential against a bucket that refills faster than a sequential client can
    drain it, so it could not fail. Made concurrent, it passed on the host and then
    on the container drew NO 429 at all: the API does its CPU-bound work inside the
    async handlers, so a container serves roughly one heatmap every two seconds, and
    a flood arriving at that rate is under the 30/min budget it is supposed to
    exceed. A probe whose result depends on how fast the server renders is not
    measuring the limiter.
    """
    absent = "definitely-not-an-indexed-image"

    def probe(n: int) -> int:
        try:
            status, _, _ = _request(
                base + f"/api/images/{absent}/heatmap?query=probe{n}",
                timeout=HEAVY_FLOOD_TIMEOUT_S,
            )
            return status
        except urllib.error.HTTPError as exc:
            return exc.code

    with concurrent.futures.ThreadPoolExecutor(max_workers=HEAVY_FLOOD) as pool:
        codes = list(pool.map(probe, range(HEAVY_FLOOD)))

    refused = codes.count(429)
    unexpected = {c for c in codes} - {404, 429}
    if unexpected:
        raise SmokeFailure(
            f"heatmap flood returned {sorted(unexpected)}; expected only 404 (allowed, "
            "no such image) and 429 (refused)"
        )

    if refused:
        print(f"  rate limiter refused {refused} of {HEAVY_FLOOD} concurrent calls on a heavy path")
    else:
        raise SmokeFailure(
            f"{HEAVY_FLOOD} concurrent calls on a heavy path drew no 429. The heavy "
            f"budget is {HEAVY_PER_MIN}/min with a burst of {HEAVY_BURST}, so a flood "
            "this size has to trip it: the limiter is off, misconfigured, or not on "
            "this path."
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check that a running deployment really works, over HTTP, from outside."
    )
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
            ("image-query heatmap", lambda: check_image_query_heatmap(base, results)),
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
