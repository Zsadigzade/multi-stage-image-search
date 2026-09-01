"""How well the heatmap localises, measured, for the API to report.

`scripts/evaluate_heatmap.py` scores the map with a pointing game against COCO
ground-truth boxes and writes the shipped arm's numbers to
reports/metrics/runs/heatmap-localisation.json. This reads them so `/api/stats`
can serve them and the viewer can see how often the overlay lands on the object.

Every figure travels with its control. A hit rate of 17.5% on small objects sounds
poor and is eleven times chance; 80.5% on large ones sounds excellent and is
1.6 times chance. Neither number means anything alone, which is why this module
refuses to load a file that is missing one.

Absent or malformed, the API reports null and the UI simply shows no figure. That
is a real state, so it is reported rather than replaced with a plausible default.
"""

from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

LOCALISATION_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "reports",
    "metrics",
    "runs",
    "heatmap-localisation.json",
)


def load_localisation(path: str = LOCALISATION_PATH) -> dict | None:
    """Read the measured pointing-game result, or None if it was not shipped."""
    if not os.path.isfile(path):
        logger.info("No heatmap localisation results at %s; the API will report none.", path)
        return None
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        strata = payload["strata"]
        if not strata:
            raise ValueError("no strata")
        for name, row in strata.items():
            for key in ("n", "hit_rate", "control"):
                if key not in row:
                    raise ValueError(f"{name} is missing {key}")
    except Exception as exc:
        logger.warning("Heatmap localisation at %s is unusable (%s); reporting none.", path, exc)
        return None

    return {
        "method": payload.get("method"),
        "protocol": payload.get("protocol"),
        "split": payload.get("split"),
        "strata": {
            name: {
                "n": int(row["n"]),
                "hit_rate": float(row["hit_rate"]),
                "control": float(row["control"]),
            }
            for name, row in strata.items()
        },
    }
