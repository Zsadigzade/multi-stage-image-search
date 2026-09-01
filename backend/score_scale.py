"""Where the score bar's endpoints come from.

A CLIP cosine is not a percentage. Text and image embeddings occupy different
regions of the space, so a text query against this index scores about 0.23 for
nonsense and about 0.34 for a good match, and the ten results on one page span
roughly 0.01. Printing `score * 100` as a percent therefore prints nearly the
same number on every card, and prints 24% for a query that means nothing at all.

So the frontend scales against measured anchors instead of against 0..1. The
anchors are produced by `scripts/measure_score_anchors.py` and committed as data
under reports/metrics/runs, rather than being written into a component, because a
number pasted into JSX cannot be re-derived and quietly becomes wrong when the
index or the model changes.

If the file is absent the API reports `null` and the frontend falls back to
showing the raw cosine on its own. That is a real state -- a deployment can ship
without reports/ -- so it is reported rather than papered over with a plausible
default. A guessed scale would be indistinguishable from a measured one on screen.
"""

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
    """Read the measured anchors, or None if they were not shipped.

    Returns one floor/ceiling pair per mode. Anything malformed is treated as
    absent and logged: a half-read scale would silently mislabel every result.
    """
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
    """Position a raw cosine on 0..1 between the measured floor and ceiling.

    Clamped, because a score can legitimately sit outside the measured range --
    the ceiling is a p99, not a maximum. Used by the tests to pin the arithmetic;
    the frontend does the same calculation so the bar can move without a request.
    """
    band = anchors[mode]
    span = band["ceiling"] - band["floor"]
    return max(0.0, min(1.0, (score - band["floor"]) / span))
