"""
FastAPI backend — main entry point.

Start with:
    cd backend
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
"""

import io
import ipaddress
import logging
import math
import os
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(__file__))
# Imported as a module, not as names: the limiter keeps its state in a
# module-level singleton, and `import backend.ratelimit` elsewhere would create a
# second, unrelated copy of it. Everything must reach the same object.
import ratelimit
from config import settings
from search_engine import (
    METRIC_SAMPLES,
    SearchEngine,
    SearchResponse,
    SearchResult,
    UnknownImage,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Also log to file for basic telemetry. Best effort: a container may run with a
# read-only or non-writable working directory, and losing the file sink is not a
# reason to refuse to start — stdout logging still works, and that is what a
# container platform collects anyway.
try:
    logs_dir = os.path.join(os.path.dirname(__file__), "..", "logs")
    os.makedirs(logs_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(logs_dir, "backend.log"))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s — %(message)s"))
    logger.addHandler(file_handler)
except OSError as exc:
    logger.warning(f"File logging disabled ({exc}); logging to stdout only.")

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

engine: SearchEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Loading search engine …")
    engine = SearchEngine()
    logger.info(f"Server ready. Index contains {engine.get_index_size()} images.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Multi-Stage Image Search API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

ratelimit.configure_from_settings(settings)
app.add_middleware(ratelimit.RateLimitMiddleware)


# Serve full-resolution images and thumbnails under /media.
#
# Mounted only where the directory exists: StaticFiles validates its directory in
# the constructor and raises RuntimeError, so on a read-only filesystem — where
# config.py could not create the directory — an unconditional mount turns a
# missing media folder into a process that refuses to start.
def _mount_media(url_path: str, directory: str, name: str) -> None:
    if os.path.isdir(directory):
        app.mount(url_path, StaticFiles(directory=directory), name=name)
    else:
        logger.warning(
            f"{directory} does not exist — {url_path} will 404. "
            "Image URLs for that set will not resolve."
        )


_mount_media("/media/images", settings.IMAGES_DIR, "images")
_mount_media("/media/thumbnails", settings.THUMBNAILS_DIR, "thumbnails")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


# Upper bound on any result count a caller may ask for. Stage 1 retrieves
# RETRIEVAL_TOP_K candidates and stage 2 can only order what it was given, so
# promising more than that would be a promise the pipeline cannot keep.
MAX_TOP_K = 50

TopK = Field(
    default=None,
    ge=1,
    le=MAX_TOP_K,
    description=f"How many results to return (1-{MAX_TOP_K}). Omit for the server default.",
)


class TextQuery(BaseModel):
    query: str
    top_k: int | None = TopK


class SearchResultOut(BaseModel):
    image_id: str
    filename: str
    retrieval_score: float
    rerank_score: float
    thumbnail_url: str
    full_url: str


class SearchResponseOut(BaseModel):
    results: list[SearchResultOut]
    total_candidates: int
    retrieval_ms: float
    rerank_ms: float
    total_ms: float
    query: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _result_to_out(r: SearchResult) -> SearchResultOut:
    """
    Build the two URLs the frontend needs, from whichever files exist.

    The deployed build ships thumbnails only — the former data/images/ held
    byte-identical copies of them, so it was 67 MB of duplication. Both URLs
    therefore have to degrade to the file that is actually on disk; emitting a
    /media/images/ URL unconditionally produced a 404 on every heatmap open.
    """
    has_thumb = os.path.isfile(os.path.join(settings.THUMBNAILS_DIR, r.filename))
    has_full = os.path.isfile(os.path.join(settings.IMAGES_DIR, r.filename))

    thumb_url = f"/media/thumbnails/{r.filename}"
    full_url = f"/media/images/{r.filename}"

    return SearchResultOut(
        image_id=r.image_id,
        filename=r.filename,
        retrieval_score=r.retrieval_score,
        rerank_score=r.rerank_score,
        thumbnail_url=thumb_url if has_thumb else full_url,
        full_url=full_url if has_full else thumb_url,
    )


def _response_to_out(resp: SearchResponse, query: str) -> SearchResponseOut:
    return SearchResponseOut(
        results=[_result_to_out(r) for r in resp.results],
        total_candidates=resp.total_candidates,
        retrieval_ms=resp.retrieval_ms,
        rerank_ms=resp.rerank_ms,
        total_ms=resp.total_ms,
        query=query,
    )


def _require_engine() -> SearchEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not ready yet.")
    if engine.get_index_size() == 0:
        raise HTTPException(
            status_code=503,
            detail=("No images indexed yet. Run the Colab notebook or `python pipeline.py` first."),
        )
    return engine


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/api/health")
async def health():
    size = engine.get_index_size() if engine else 0
    return {"status": "ok", "indexed_images": size}


@app.post("/api/search/text", response_model=SearchResponseOut)
async def search_text(body: TextQuery):
    eng = _require_engine()
    resp = await eng.search_text(body.query, top_k=body.top_k)
    return _response_to_out(resp, body.query)


class ImageURLQuery(BaseModel):
    url: str
    top_k: int | None = TopK


def _load_and_prepare_image_from_bytes(data: bytes):
    from PIL import Image as PILImage

    if not data:
        raise HTTPException(400, "Empty image payload.")

    # Enforce max upload size in bytes
    if len(data) > settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, "Image too large.")

    try:
        img = PILImage.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        # `from None`: the PIL traceback describes the caller's malformed upload,
        # not a fault in this server, and chaining it onto the HTTP error only
        # makes the log noisier.
        raise HTTPException(400, "Invalid image file.") from None

    # Downscale very large images to a reasonable max dimension
    max_dim = getattr(settings, "MAX_IMAGE_DIMENSION", None)
    if max_dim and (img.width > max_dim or img.height > max_dim):
        img.thumbnail((max_dim, max_dim))

    return img


@app.post("/api/search/image", response_model=SearchResponseOut)
async def search_image(
    file: Annotated[UploadFile, File()],
    top_k: Annotated[int | None, Query(ge=1, le=MAX_TOP_K)] = None,
):
    """
    Accept a multipart file upload and run image-based search.

    `top_k` rides in the query string rather than the body, because the body is
    multipart form data and mixing a JSON field into it would be worse than the
    small inconsistency of reading it from the URL.

    The upload is a *query*, not a corpus addition: it is never written into the
    index. Indexing it would let any search silently mutate the benchmark set and
    invalidate Recall@K. Use `scripts/index_images.py` to add images on purpose.
    """
    eng = _require_engine()

    data = await file.read()
    image = _load_and_prepare_image_from_bytes(data)

    resp = await eng.search_image(image, top_k=top_k)
    return _response_to_out(resp, "image-query")


def _assert_fetchable_url(url: str) -> None:
    """
    Reject URLs that would make the server fetch from its own network.

    Without this the endpoint is an SSRF primitive: a caller could reach
    localhost services, private LAN hosts, or a cloud metadata endpoint and read
    the response through the error message.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(400, "Only http and https URLs are supported.")
    if not parsed.hostname:
        raise HTTPException(400, "URL has no host.")

    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 0, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise HTTPException(400, "Could not resolve host.") from None

    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_reserved
            or address.is_multicast
            or address.is_unspecified
        ):
            raise HTTPException(400, "Refusing to fetch from a non-public address.")


@app.post("/api/search/image_url", response_model=SearchResponseOut)
async def search_image_url(body: ImageURLQuery):
    """Fetch an image by URL, resize if needed, and run image-based search."""
    eng = _require_engine()

    _assert_fetchable_url(body.url)
    max_bytes = settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024

    try:
        with urllib.request.urlopen(body.url, timeout=10) as remote:
            declared = remote.headers.get("Content-Length")
            if declared and int(declared) > max_bytes:
                raise HTTPException(413, "Image too large.")
            # Read one byte past the limit so an oversized body is detected even
            # when Content-Length is absent or lying.
            data = remote.read(max_bytes + 1)
    except HTTPException:
        raise
    except urllib.error.HTTPError as e:
        raise HTTPException(status_code=e.code, detail=f"Could not fetch image: {e}") from e
    except Exception as e:
        raise HTTPException(400, f"Could not fetch image: {e}") from e

    if len(data) > max_bytes:
        raise HTTPException(413, "Image too large.")

    image = _load_and_prepare_image_from_bytes(data)
    resp = await eng.search_image(image, top_k=body.top_k)
    return _response_to_out(resp, body.url)


@app.get("/api/similar/{image_id}", response_model=SearchResponseOut)
async def search_similar(
    image_id: str,
    top_k: Annotated[int | None, Query(ge=1, le=MAX_TOP_K)] = None,
):
    """
    Find images like one already in the index, by id.

    The frontend previously answered this by downloading the result's full image
    into the browser, wrapping it in a File, and posting it back to
    /api/search/image — a full round trip carrying an image this server had
    indexed itself. The embedding is already stored, so this mode runs no CLIP
    inference at all.

    The query image is excluded from its own results: it is always its own
    nearest neighbour, and returning it as the top match reads as a bug.
    """
    eng = _require_engine()
    try:
        resp = await eng.search_similar(image_id, top_k=top_k)
    except UnknownImage:
        raise HTTPException(404, f"Image {image_id} is not in the index.") from None

    # A machine-readable marker rather than the filename. The filename would be
    # a plausible-looking lie — nothing was searched for by name — and it would
    # then be fed to the heatmap endpoint as if it were a user's text query.
    return _response_to_out(resp, f"similar:{image_id}")


@app.get("/api/images/{image_id}/heatmap")
async def get_heatmap(
    image_id: str,
    query: Annotated[str, Query(description="Text query used to generate the heatmap")],
):
    """
    Returns a JPEG image with the attention heatmap overlay.
    Called when the user clicks 'Show Heatmap' on a result card.
    """
    eng = _require_engine()
    try:
        heatmap_b64 = eng.get_heatmap(image_id, query)
    except FileNotFoundError:
        raise HTTPException(404, f"Image {image_id} not found on disk.") from None
    except Exception as exc:
        logger.error(f"Heatmap error: {exc}")
        # Chained: a 500 here is this server's fault and the cause belongs in
        # the traceback, unlike the client-error cases above.
        raise HTTPException(500, "Could not generate heatmap.") from exc

    return {"heatmap_base64": heatmap_b64, "image_id": image_id}


@app.get("/api/stats")
async def get_stats():
    """
    What the pipeline is made of, including how the heatmaps are produced.

    The explainability parameters are served rather than written into the UI on
    purpose. The frontend states a method next to every overlay — Grad-CAM at a
    given fraction of ViT depth, on a given patch grid — and a hardcoded "75 %"
    would keep asserting itself after someone retuned the constant. The caption
    is a claim about how the picture was made, so it reads from the same source
    the picture does.
    """
    size = engine.get_index_size() if engine else 0

    import torch
    from models.attention_viz import PATCH_GRID
    from models.clip_encoder import GRADCAM_DEPTH

    grid = PATCH_GRID.get(settings.CLIP_RETRIEVAL_MODEL, (7, 7))

    return {
        "indexed_images": size,
        "gpu_available": torch.cuda.is_available(),
        "retrieval_model": settings.CLIP_RETRIEVAL_MODEL,
        # What is loaded, not what is configured. This field used to echo
        # settings.CLIP_RERANK_MODEL unconditionally, so the API answered
        # "ViT-L/14" while running with LOAD_RERANK_MODEL off and no
        # images_vitl14 collection to score against — the same defect class as
        # top_k being accepted and discarded, and a claim the report disavows.
        # None means stage 2 is exact cosine in the retrieval space.
        "rerank_model": engine.active_rerank_model_name() if engine else None,
        "rerank_mode": engine.rerank_mode() if engine else None,
        "heatmap": {
            "method": "Grad-CAM",
            "depth_fraction": GRADCAM_DEPTH,
            "patch_grid": list(grid),
            "conditioned_on": "text query",
        },
    }


def _nearest_rank(samples: list[float], percentile: float) -> float:
    """
    Nearest-rank percentile: the smallest observed value at or above the given
    rank, with no interpolation.

    Chosen over `statistics.quantiles` deliberately. An interpolated p95 is a
    number between two samples — a latency that was never measured — and these
    figures go into a report whose argument is that every number traces to a
    run. Nearest-rank always returns a reading that actually happened.
    """
    ordered = sorted(samples)
    rank = math.ceil(percentile * len(ordered))
    return round(ordered[min(len(ordered) - 1, max(0, rank - 1))], 1)


@app.get("/api/metrics")
async def get_metrics():
    """
    Recent latency, per pipeline stage.

    Previously a single mean over whole-request times, which hid both the stage
    split — stage 1 dominates, stage 2 is a rounding error — and the tail, which
    is the only part of a latency distribution worth discussing.
    """
    eng = _require_engine()
    metrics = getattr(eng, "metrics", {}) or {}

    def _bucket(name: str) -> dict:
        samples = list(metrics.get(name, []))
        if not samples:
            return {"count": 0, "p50_ms": None, "p95_ms": None}
        return {
            "count": len(samples),
            "p50_ms": _nearest_rank(samples, 0.50),
            "p95_ms": _nearest_rank(samples, 0.95),
        }

    return {
        "retrieval": _bucket("retrieval_ms"),
        "rerank": _bucket("rerank_ms"),
        "total": _bucket("total_ms"),
        "heatmap": _bucket("heatmap_ms"),
        # How the samples were produced. A p95 read without this cannot tell an
        # upload, which encodes an image, from a similar-search, which encodes
        # nothing at all.
        "modes": dict(metrics.get("modes", {})),
        "window": METRIC_SAMPLES,
    }


# ---------------------------------------------------------------------------
# Single-page app
# ---------------------------------------------------------------------------
#
# Mounted last, and only last. A mount at "/" matches every path, so registering
# it above the API routes would make /api/health return index.html with a 200 —
# a failure that looks healthy from the outside.
#
# In development this directory does not exist and Vite serves the SPA on :5173,
# proxying /api and /media here. In the container it does exist, and this is the
# only thing listening: one process, one port, same origin.

_spa_index = os.path.join(settings.FRONTEND_DIST, "index.html")
if os.path.isfile(_spa_index):
    app.mount(
        "/",
        StaticFiles(directory=settings.FRONTEND_DIST, html=True),
        name="spa",
    )
    logger.info(f"Serving the built frontend from {settings.FRONTEND_DIST}")
else:
    logger.info(
        f"No frontend build at {settings.FRONTEND_DIST} — API only. "
        "Run `npm run build` in frontend/ to serve the SPA from here."
    )
