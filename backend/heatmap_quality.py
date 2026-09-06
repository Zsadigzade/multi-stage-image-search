from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

RUNS = os.path.join(os.path.dirname(__file__), "..", "reports", "metrics", "runs")

LOCALISATION_PATH = os.path.join(RUNS, "heatmap-localisation.json")
IMAGE_LOCALISATION_PATH = os.path.join(RUNS, "dino-saliency-localisation.json")


def load_localisation(path: str = LOCALISATION_PATH) -> dict | None:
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


def load_image_localisation() -> dict | None:
    return load_localisation(IMAGE_LOCALISATION_PATH)
