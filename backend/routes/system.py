import math

import engine_state
import torch
from config import settings
from fastapi import APIRouter
from heatmap_quality import load_image_localisation, load_localisation
from metrics import METRIC_SAMPLES
from models.attention_viz import geometry_for
from models.clip_encoder import GRADCAM_DEPTH
from score_scale import load_anchors

router = APIRouter(prefix="/api")

# Read once, at import, for both states the reranker can be in; each request only picks
# the entry for the model actually loaded. A band measured in one space scales nothing
# in another.
SCORE_ANCHORS = {
    None: load_anchors(),
    settings.CLIP_RERANK_MODEL: load_anchors(rerank_model=settings.CLIP_RERANK_MODEL),
}
HEATMAP_LOCALISATION = load_localisation()
IMAGE_HEATMAP_LOCALISATION = load_image_localisation()


@router.get("/health")
async def health():
    engine = engine_state.engine
    return {"status": "ok", "indexed_images": engine.get_index_size() if engine else 0}


@router.get("/stats")
async def get_stats():
    engine = engine_state.engine
    image_model = engine.active_image_model_name() if engine else None

    return {
        "indexed_images": engine.get_index_size() if engine else 0,
        "gpu_available": torch.cuda.is_available(),
        "retrieval_model": settings.CLIP_RETRIEVAL_MODEL,
        "rerank_model": engine.active_rerank_model_name() if engine else None,
        "rerank_mode": engine.rerank_mode() if engine else None,
        "image_query_model": engine.active_image_model_name() if engine else None,
        "image_query_space": engine.image_space() if engine else None,
        "image_query_reason": engine.image_space_reason if engine else None,
        "heatmap": {
            "text": {
                "model": settings.CLIP_RETRIEVAL_MODEL,
                "method": "gradient x activation",
                "depth_fraction": GRADCAM_DEPTH,
                "patch_grid": list(geometry_for(settings.CLIP_RETRIEVAL_MODEL).grid),
                "conditioned_on": "text query",
                "localisation": HEATMAP_LOCALISATION,
            },
            # The second CLIP map, and the one with no measurement at all. It answers
            # when the backward pass captures no gradient, which returns normally, so
            # for a long time it was served under the row above and printed that row's
            # 17.5/59.0/80.5 beside a map nobody has scored. A method with no number
            # says so; it does not borrow one.
            "patch_similarity": {
                "model": settings.CLIP_RETRIEVAL_MODEL,
                "method": "patch embedding x query embedding",
                "patch_grid": list(geometry_for(settings.CLIP_RETRIEVAL_MODEL).grid),
                "conditioned_on": "text query",
                "localisation": None,
            },
            # The third method a heatmap response can name. It is served when a
            # request carries no query at all, and when Grad-CAM fails and the
            # rollout answers instead. It has its own measurement and it is a bad
            # one -- 51.0% against a 50.4% random-patch control on large objects --
            # so it must not borrow the row above, whose localisation the interface
            # would otherwise print beside it.
            "unconditional": {
                "model": settings.CLIP_RETRIEVAL_MODEL,
                "method": "attention rollout",
                "patch_grid": list(geometry_for(settings.CLIP_RETRIEVAL_MODEL).grid),
                "conditioned_on": None,
                "localisation": None,
            },
            "image": _image_heatmap(image_model, engine.image_space_reason if engine else None),
        },
        "score_anchors": _score_anchors(engine.active_rerank_model_name() if engine else None),
    }


def _score_anchors(rerank_model: str | None) -> dict | None:
    if rerank_model in SCORE_ANCHORS:
        return SCORE_ANCHORS[rerank_model]
    base = SCORE_ANCHORS.get(None)
    return {**base, "text": None} if base else None


def _image_heatmap(image_model: str | None, reason: str | None) -> dict:
    if image_model is None:
        # With no image space loaded, every image query answers 503, so there is no
        # image heatmap for this entry to describe. It used to describe one anyway --
        # model ViT-B/32, method "clip attention" -- naming a map that cannot be
        # produced in the one state where it cannot be produced. Report the state.
        return {
            "model": None,
            "method": None,
            "patch_grid": None,
            "conditioned_on": None,
            "localisation": None,
            "unavailable": reason or "no image space is loaded, so image queries 503",
        }
    return {
        "model": image_model,
        "method": "patch similarity",
        "patch_grid": list(geometry_for(image_model).grid),
        "conditioned_on": "query image",
        "localisation": IMAGE_HEATMAP_LOCALISATION,
    }


def _nearest_rank(samples: list[float], percentile: float) -> float:
    ordered = sorted(samples)
    rank = math.ceil(percentile * len(ordered))
    return round(ordered[min(len(ordered) - 1, max(0, rank - 1))], 1)


def _bucket(samples: list[float]) -> dict:
    if not samples:
        return {"count": 0, "p50_ms": None, "p95_ms": None}
    return {
        "count": len(samples),
        "p50_ms": _nearest_rank(samples, 0.50),
        "p95_ms": _nearest_rank(samples, 0.95),
    }


@router.get("/metrics")
async def get_metrics():
    engine = engine_state.require_engine()
    metrics = engine.metrics

    return {
        "retrieval": _bucket(metrics.samples("retrieval_ms")),
        "rerank": _bucket(metrics.samples("rerank_ms")),
        "total": _bucket(metrics.samples("total_ms")),
        "heatmap": _bucket(metrics.samples("heatmap_ms")),
        "modes": dict(metrics.modes),
        "window": metrics.window or METRIC_SAMPLES,
    }
