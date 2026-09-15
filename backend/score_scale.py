from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

ANCHORS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "reports", "metrics", "runs", "score-anchors.json"
)

MODES = ("text", "image")


def _band(entry) -> dict:
    floor, ceiling = float(entry["floor"]), float(entry["ceiling"])
    if not ceiling > floor:
        raise ValueError(f"ceiling {ceiling} is not above floor {floor}")
    return {"floor": floor, "ceiling": ceiling}


def load_anchors(path: str = ANCHORS_PATH, rerank_model: str | None = None) -> dict | None:
    """The bands the result bars are scaled by, for the space that produced the score.

    A text result's bar scales its rerank_score. With no reranker loaded that is a
    ViT-B/32 cosine; with ViT-L/14 loaded it is a ViT-L/14 cosine, which runs about 0.05
    lower, so scaling it by the ViT-B/32 band put every bar at zero. A reranker's text
    band comes from its own measurement or not at all.
    """
    if not os.path.isfile(path):
        logger.info("No score anchors at %s; the UI will show raw cosine only.", path)
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        anchors: dict[str, dict | None] = {mode: _band(payload["anchors"][mode]) for mode in MODES}
    except Exception as exc:
        logger.warning("Score anchors at %s are unusable (%s); reporting none.", path, exc)
        return None

    if rerank_model is not None:
        try:
            anchors["text"] = _band(payload["rerank_anchors"][rerank_model]["text"])
        except Exception as exc:
            logger.warning(
                "No usable text band measured for reranker %s (%s); its bars show raw scores.",
                rerank_model,
                exc,
            )
            anchors["text"] = None
    return anchors


def to_strength(score: float, anchors: dict, mode: str) -> float:
    band = anchors[mode]
    span = band["ceiling"] - band["floor"]
    return max(0.0, min(1.0, (score - band["floor"]) / span))
