"""Measure how much of the crop the overlay visibly marks, not how much it paints.

`display_scale` decides which patches are salient; this measures how many of those
pixels a reader can actually see. The two are not the same, because the overlay
suppresses the low end twice: opacity is proportional to the value, and the colormap
is near-black at its floor, so a patch just above the display floor is a black wash
at 5% alpha over the photograph -- no visible mark at all. That is invisible on
DINOv2's maps in particular, whose peak sits around 1.5 to 2.2 sigma where CLIP's
reaches 5.

The rule is registered here before the numbers are read: the renderer keeps the
simplest arm whose median visible share reaches the salient share on BOTH families.
An arm that only rescues one family is not enough, and an arm that paints more than
the map says is salient is over-drawing.

    python scripts/measure_overlay_visibility.py --n 200
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import settings  # noqa: E402
from models.attention_viz import (  # noqa: E402
    GEOMETRIES,
    OVERLAY_ALPHA,
    crop_box,
    display_scale,
    drop_speckle,
)

RUNS = os.path.join(os.path.dirname(__file__), "..", "reports", "metrics", "runs")
OUT = os.path.join(RUNS, "overlay-visibility.json")

VISIBLE_DELTA = 16

FAMILIES = [
    ("clip gradient x activation, 7x7", "heatmap-saliency-cache.npz", "gradact", "ViT-B/32"),
    (
        "dinov2 patch similarity, 16x16",
        "dino-saliency-cache.npz",
        "dinov2-patch-similarity",
        "dinov2",
    ),
]

# lo is where the colormap ramp starts, so the low end is not also near-black; gamma is
# the exponent on the opacity, so the low end is not suppressed twice. lo=0, gamma=0.5
# is what ships. Registered in reports/metrics/opacity-ramp-preregistration.md.
ARMS = [
    (f"lo={lo:<3} gamma={gamma}", lo, gamma) for lo in (0, 96, 128) for gamma in (0.5, 0.33, 0.25)
]

# Smallest lo first, then the gamma closest to the shipped 0.5. Least change from what
# ships, decided before the numbers rather than after them.
SIMPLICITY = sorted(ARMS, key=lambda arm: (arm[1], abs(arm[2] - 0.5)))

MAX_OVERDRAW = 1.25


def _overlay(photo: np.ndarray, scaled: np.ndarray, grid, geometry, lo: int, gamma: float):
    height, width = photo.shape[:2]
    left, top, right, bottom = crop_box(width, height, geometry.input_size, geometry.resize_short)
    field = cv2.resize(
        scaled.reshape(grid).astype(np.float32),
        (right - left, bottom - top),
        interpolation=cv2.INTER_CUBIC,
    )
    field = np.clip(field, 0.0, 1.0)
    index = (lo + field * (255 - lo)).astype(np.uint8)
    colour = cv2.cvtColor(cv2.applyColorMap(index, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB).astype(
        np.float32
    )
    # The shipped alpha, not a copy of it: this script scored 0.45 for weeks after the
    # renderer had been measured at something else, and a stale instrument reports on a
    # renderer that does not exist.
    opacity = (OVERLAY_ALPHA * np.power(field, gamma))[..., None]

    window = photo[top:bottom, left:right].astype(np.float32)
    painted = opacity * colour + (1.0 - opacity) * window
    return np.abs(painted - window).max(axis=2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    results = []
    for name, filename, arm, geometry_key in FAMILIES:
        cache = np.load(os.path.join(RUNS, filename))
        keys = [k for k in cache.files if k.startswith(f"{arm}|")][: args.n]
        geometry = GEOMETRIES[geometry_key]
        side = int(round(float(np.sqrt(len(cache[keys[0]])))))

        salient: list[float] = []
        visible: dict[str, list[float]] = {label: [] for label, _, _ in ARMS}

        for key in keys:
            image_id = key.split("|")[1]
            path = os.path.join(settings.THUMBNAILS_DIR, f"{image_id}.jpg")
            if not os.path.isfile(path):
                continue
            photo = np.array(Image.open(path).convert("RGB"))
            # After drop_speckle, because that is what the renderer draws.
            scaled = drop_speckle(display_scale(np.asarray(cache[key], dtype=float)), (side, side))
            salient.append(float((scaled > 0).mean()))
            for label, lo, gamma in ARMS:
                delta = _overlay(photo, scaled, (side, side), geometry, lo, gamma)
                visible[label].append(float((delta >= VISIBLE_DELTA).mean()))

        results.append(
            {
                "family": name,
                "n": len(salient),
                "salient_share_median": round(float(np.median(salient)), 4),
                "arms": {
                    label: round(float(np.median(values)), 4) for label, values in visible.items()
                },
            }
        )

    def within(row: dict, label: str) -> bool:
        salient = row["salient_share_median"]
        visible = row["arms"][label]
        return salient <= visible <= salient * MAX_OVERDRAW

    kept = next(
        (label for label, _, _ in SIMPLICITY if all(within(row, label) for row in results)),
        None,
    )

    payload = {
        "rule": (
            "the simplest arm whose median visible share reaches the salient share on both "
            f"families without exceeding it by more than {int((MAX_OVERDRAW - 1) * 100)}%; "
            "simplest is the smallest colormap floor, then the gamma closest to 0.5"
        ),
        "max_overdraw": MAX_OVERDRAW,
        "visible_delta": VISIBLE_DELTA,
        "arm": kept,
        "families": results,
    }
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    for row in results:
        print(f"  {row['family']}  n={row['n']}  salient {100 * row['salient_share_median']:.1f}%")
        for label, _, _ in ARMS:
            share = row["arms"][label]
            mark = "reaches" if share >= row["salient_share_median"] else "       "
            print(f"      {label:34} visible {100 * share:5.1f}%  {mark}")
    print(f"\nkept: {kept}")
    print(f"wrote {OUT}")
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
