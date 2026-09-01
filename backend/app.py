"""
FastAPI backend. Run it with:
    uvicorn app:app --host 0.0.0.0 --port 8000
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
# Import the module, not the names inside it. The limiter keeps its counters in a
# module-level object, and importing it a second way makes a second copy.
import ratelimit
from config import settings
from heatmap_quality import load_localisation
from score_scale import load_anchors
from search_engine import (
    MAX_POOL,
    METRIC_SAMPLES,
    SearchEngine,
    SearchResponse,
    SearchResult,
    UnknownImage,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Also log to a file. If the folder is not writable (can happen in Docker) we just
# keep logging to stdout instead of crashing on startup.
try:
    logs_dir = os.path.join(os.path.dirname(__file__), "..", "logs")
    os.makedirs(logs_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(logs_dir, "backend.log"))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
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


# Serve images and thumbnails under /media.
# Only mount if the folder exists, because StaticFiles raises RuntimeError on a
# missing directory and that would stop the server from starting at all.
def _mount_media(url_path: str, directory: str, name: str) -> None:
    if os.path.isdir(directory):
        app.mount(url_path, StaticFiles(directory=directory), name=name)
    else:
        logger.warning(f"{directory} does not exist, so {url_path} will return 404.")


_mount_media("/media/images", settings.IMAGES_DIR, "images")
_mount_media("/media/thumbnails", settings.THUMBNAILS_DIR, "thumbnails")


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


# Most results a caller can ask for. Stage 1 only fetches RETRIEVAL_TOP_K
# candidates and stage 2 just reorders them, so we cannot return more than this.
#
# Read from the setting rather than written out again. When this was the literal
# 50 it agreed with the default pool by coincidence: SearchEngine._effective_top_k
# clamps against settings.RETRIEVAL_TOP_K, so lowering the pool to 20 left the
# schema still accepting top_k=50 and the endpoint answering 200 with 20 results.
# A parameter the schema accepts and the behaviour quietly ignores is the same
# defect the original top_k had.
MAX_TOP_K = settings.RETRIEVAL_TOP_K

# The schema bound is MAX_POOL, not MAX_TOP_K, because a request that widens its
# own pool can legitimately ask for more than the default ceiling. The real limit
# is per-request and lives in _check_top_k; this bound only keeps absurd values out
# of the handler.
TopK = Field(
    default=None,
    ge=1,
    le=MAX_POOL,
    description=(
        f"How many results to return. The real ceiling is this request's candidate "
        f"pool, {MAX_TOP_K} by default and up to {MAX_POOL} if pool is raised. Omit "
        "for the server default."
    ),
)


Pool = Field(
    default=None,
    ge=1,
    le=MAX_POOL,
    description=(
        f"How many candidates stage 1 retrieves (1-{MAX_POOL}). Omit for the server "
        "default. Widening raises the ceiling on what any ranking can reach."
    ),
)


def _check_top_k(top_k: int | None, pool: int | None = None) -> None:
    """Refuse a top_k the engine could not honour, rather than quietly returning less.

    Stage 2 can only reorder what stage 1 fetched, so the answerable ceiling is the
    pool -- the request's own if it set one, otherwise the configured default. The
    schema bound is fixed when this module is imported and cannot see either, which
    is why this check reads them at request time.

    Refusing is the point: silently returning 20 results for a request that asked
    for 50 is how top_k was broken the first time.
    """
    ceiling = SearchEngine._effective_pool(pool)
    if top_k is not None and top_k > ceiling:
        raise HTTPException(
            422,
            f"top_k={top_k} exceeds the {ceiling} candidates stage 1 retrieves. "
            f"Ask for {ceiling} or fewer, or raise pool.",
        )


class TextQuery(BaseModel):
    query: str
    top_k: int | None = TopK
    pool: int | None = Pool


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
    """Build the two image URLs the frontend needs.

    We only ship thumbnails, so data/images/ is usually empty. Each URL falls back
    to the file that actually exists, otherwise the browser gets a 404.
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
    _check_top_k(body.top_k, body.pool)
    eng = _require_engine()
    resp = await eng.search_text(body.query, top_k=body.top_k, pool=body.pool)
    return _response_to_out(resp, body.query)


class ImageURLQuery(BaseModel):
    url: str
    top_k: int | None = TopK
    pool: int | None = Pool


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
        # from None because the PIL error is about the user's file, not our bug.
        raise HTTPException(400, "Invalid image file.") from None

    # Downscale very large images to a reasonable max dimension
    max_dim = settings.MAX_IMAGE_DIMENSION
    if max_dim and (img.width > max_dim or img.height > max_dim):
        img.thumbnail((max_dim, max_dim))

    return img


@app.post("/api/search/image", response_model=SearchResponseOut)
async def search_image(
    file: Annotated[UploadFile, File()],
    top_k: Annotated[int | None, Query(ge=1, le=MAX_TOP_K)] = None,
    pool: Annotated[int | None, Query(ge=1, le=MAX_POOL)] = None,
):
    """Search with an uploaded image.

    top_k comes from the query string because the body is multipart form data.

    The upload is only used as a query. It is never added to the index. If uploads
    were indexed then searching would keep changing the dataset and all the
    Recall@K numbers would be wrong. Use scripts/index_images.py to add images.
    """
    _check_top_k(top_k, pool)
    eng = _require_engine()

    data = await file.read()
    image = _load_and_prepare_image_from_bytes(data)

    resp = await eng.search_image(image, top_k=top_k)
    return _response_to_out(resp, "image-query")


def _assert_fetchable_url(url: str) -> None:
    """Block URLs that point back into our own network (SSRF protection).

    Without this check someone could make the server fetch localhost or a private
    LAN address and read the answer out of the error message.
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
    _check_top_k(body.top_k, body.pool)
    eng = _require_engine()

    _assert_fetchable_url(body.url)
    max_bytes = settings.MAX_IMAGE_UPLOAD_MB * 1024 * 1024

    try:
        with urllib.request.urlopen(body.url, timeout=10) as remote:
            declared = remote.headers.get("Content-Length")
            if declared and int(declared) > max_bytes:
                raise HTTPException(413, "Image too large.")
            # Read one extra byte so we still catch a too-big image when the
            # Content-Length header is missing or wrong.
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
    resp = await eng.search_image(image, top_k=body.top_k, pool=body.pool)
    return _response_to_out(resp, body.url)


@app.get("/api/similar/{image_id}", response_model=SearchResponseOut)
async def search_similar(
    image_id: str,
    top_k: Annotated[int | None, Query(ge=1, le=MAX_TOP_K)] = None,
    pool: Annotated[int | None, Query(ge=1, le=MAX_POOL)] = None,
):
    """Find images similar to one that is already in the index.

    The embedding is already stored, so this runs no CLIP inference at all. The
    query image itself is left out of the results, otherwise it would always come
    back as the first match.
    """
    _check_top_k(top_k, pool)
    eng = _require_engine()
    try:
        resp = await eng.search_similar(image_id, top_k=top_k, pool=pool)
    except UnknownImage:
        raise HTTPException(404, f"Image {image_id} is not in the index.") from None

    # Return a marker instead of the filename. There was no text query here, and
    # the frontend would pass whatever we put here to the heatmap endpoint.
    return _response_to_out(resp, f"similar:{image_id}")


@app.get("/api/images/{image_id}/heatmap")
async def get_heatmap(
    image_id: str,
    query: Annotated[str, Query(description="Text query used to generate the heatmap")],
):
    """Return the heatmap overlay as a base64 JPEG.

    Called when the user clicks "Show Heatmap" on a result card.
    """
    eng = _require_engine()
    try:
        heatmap = eng.get_heatmap(image_id, query)
    except FileNotFoundError:
        raise HTTPException(404, f"Image {image_id} not found on disk.") from None
    except Exception as exc:
        logger.error(f"Heatmap error: {exc}")
        # Keep the cause here, a 500 is our bug and we want it in the traceback.
        raise HTTPException(500, "Could not generate heatmap.") from exc

    # localised says whether there is a map at all. When it is false the bytes are
    # the plain picture: a query that matches no part of an image produces a
    # signal with nothing positive in it, and normalising that into an overlay
    # produced a confident, inverted map. Reporting the state beats drawing one.
    return {
        "heatmap_base64": heatmap.image_base64,
        "image_id": image_id,
        "localised": heatmap.localised,
        "reason": heatmap.reason,
    }


# Read once at import. Regenerating the anchors needs a restart, which is the
# honest behaviour: the number on screen should change only when someone re-runs
# the measurement and redeploys, not because a file changed under a live process.
SCORE_ANCHORS = load_anchors()

# The measured pointing-game result for the map that ships, or None if it was not
# shipped. Read once, for the same reason as the anchors above.
HEATMAP_LOCALISATION = load_localisation()


@app.get("/api/stats")
async def get_stats():
    """What the pipeline is made of, plus the heatmap settings.

    The heatmap values are sent to the frontend instead of being hardcoded there,
    so the caption under an overlay still matches after the constants change.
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
        # Report the model that is actually loaded, not the one in the config.
        # This used to just echo CLIP_RERANK_MODEL, so it answered "ViT-L/14" even
        # when no reranker was loaded at all. None means stage 2 is plain cosine.
        "rerank_model": engine.active_rerank_model_name() if engine else None,
        "rerank_mode": engine.rerank_mode() if engine else None,
        "heatmap": {
            # Named for what it computes, not for what it resembles. The saliency
            # is gradient x activation summed over channels; channel-weighted
            # Grad-CAM proper was implemented and measured against it and did not
            # win, so calling this Grad-CAM would report a method that is not
            # running. See reports/metrics/heatmap-localisation.md.
            "method": "gradient x activation",
            "depth_fraction": GRADCAM_DEPTH,
            "patch_grid": list(grid),
            "conditioned_on": "text query",
            # How often the hottest patch lands on the queried object, with the
            # random-patch control beside it. Null when the measurement was not
            # shipped.
            "localisation": HEATMAP_LOCALISATION,
        },
        # Measured floor and ceiling for the result strength bar, or null when the
        # anchors file was not shipped. See backend/score_scale.py -- the frontend
        # shows the raw cosine alone rather than inventing a scale.
        "score_anchors": SCORE_ANCHORS,
    }


def _nearest_rank(samples: list[float], percentile: float) -> float:
    """Nearest-rank percentile, no interpolation.

    Not statistics.quantiles, because that averages two samples and gives back a
    latency nobody ever measured. These numbers go into the report.
    """
    ordered = sorted(samples)
    rank = math.ceil(percentile * len(ordered))
    return round(ordered[min(len(ordered) - 1, max(0, rank - 1))], 1)


@app.get("/api/metrics")
async def get_metrics():
    """Recent latency for each pipeline stage.

    Split per stage and reported as p50/p95, because one overall mean hides both
    where the time goes and how bad the slow requests get.
    """
    eng = _require_engine()
    metrics = eng.metrics or {}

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
        # Which kinds of search produced these samples. An upload encodes an image
        # and a similar-search encodes nothing, so the p95 means different things.
        "modes": dict(metrics.get("modes", {})),
        "window": METRIC_SAMPLES,
    }


# ---------------------------------------------------------------------------
# React frontend
# ---------------------------------------------------------------------------
#
# This must stay last. A mount on "/" matches every path, so if it were above the
# API routes then /api/health would return index.html with status 200.
#
# In development this folder does not exist and Vite serves the frontend on port
# 5173. In Docker it does exist and this process serves everything.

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
        f"No frontend build at {settings.FRONTEND_DIST}, serving the API only. "
        "Run `npm run build` in frontend/ to serve the SPA from here."
    )
