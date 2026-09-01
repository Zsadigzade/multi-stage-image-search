from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

ANCHORS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "reports", "metrics", "runs", "score-anchors.json"
)

MODES = ("text", "image")


def load_anchors(path: str = ANCHORS_PATH) -> dict | None:
    if not os.path.isfile(path):
        logger.info("No score anchors at %s; the UI will show raw cosine only.", path)
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        anchors = payload["anchors"]
        for mode in MODES:
            floor, ceiling = anchors[mode]["floor"], anchors[mode]["ceiling"]
            if not ceiling > floor:
                raise ValueError(f"{mode}: ceiling {ceiling} is not above floor {floor}")
    except Exception as exc:
        logger.warning("Score anchors at %s are unusable (%s); reporting none.", path, exc)
        return None

    return {
        mode: {
            "floor": float(anchors[mode]["floor"]),
            "ceiling": float(anchors[mode]["ceiling"]),
        }
        for mode in MODES
    }


def to_strength(score: float, anchors: dict, mode: str) -> float:
    band = anchors[mode]
    span = band["ceiling"] - band["floor"]
    return max(0.0, min(1.0, (score - band["floor"]) / span))
