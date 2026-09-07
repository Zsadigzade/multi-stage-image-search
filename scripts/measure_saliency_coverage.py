"""Score every patch of the overlay against the object, not one of them.

The pointing game asks whether the single hottest patch lands on the queried object.
It is silent about the other 48 or 255, which is how six defects in the renderer
reached production. This asks a different question: does the region the overlay
actually paints agree with the region the object occupies?

It exists because `display_scale` sets its floor with a quantile, which is a rank, so
it keeps a fixed number of patches whatever the map says -- 20 of 256 on every DINOv2
map ever measured, standard deviation zero, the same 20 for a giraffe filling the
frame and a stop sign filling 2% of it.

Rule, arms and gates are registered in
reports/metrics/saliency-coverage-preregistration.md, committed before this ran.

    python scripts/measure_saliency_coverage.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from models import attention_viz as av  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(ROOT, "reports", "metrics", "runs")
THUMBS = os.path.join(ROOT, "data", "thumbnails")
SAMPLE = os.path.join(RUNS, "heatmap-sample.json")
OUT = os.path.join(RUNS, "saliency-coverage.json")

FAMILIES = [
    ("clip gradient x activation, 7x7", "heatmap-saliency-cache.npz", "gradact", "ViT-B/32"),
    (
        "dinov2 patch similarity, 16x16",
        "dino-saliency-cache.npz",
        "dinov2-patch-similarity",
        "dinov2",
    ),
]

ARMS = ("A former quantile", "B mean+0.5sd", "C mean+1.0sd", "D mean+1.5sd", "E otsu")

FORMER_SHARE = 0.075

SHARE_CLAMP = (0.02, 0.50)
COLLAPSE_SHARE = 0.02
MAX_COLLAPSE_RATE = 0.017
MIN_RESPONSIVENESS = 0.20


def _otsu(values: np.ndarray, bins: int = 256) -> float:
    """The threshold that best splits the map into two groups by variance.

    Parameter-free, which is the point of including it: every other adaptive arm
    carries a sigma multiplier somebody has to choose.
    """
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return lo
    counts, edges = np.histogram(values, bins=bins, range=(lo, hi))
    weights = counts.astype(float) / counts.sum()
    centres = (edges[:-1] + edges[1:]) / 2.0

    w0 = np.cumsum(weights)
    w1 = 1.0 - w0
    running = np.cumsum(weights * centres)
    m0 = running / np.maximum(w0, 1e-12)
    m1 = (running[-1] - running) / np.maximum(w1, 1e-12)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centres[int(np.argmax(between))])


def _floor(values: np.ndarray, arm: str) -> float:
    if arm.startswith("A"):
        return float(np.quantile(values, 1.0 - FORMER_SHARE))

    if arm.startswith("E"):
        floor = _otsu(values)
    else:
        multiplier = {"B": 0.5, "C": 1.0, "D": 1.5}[arm[0]]
        floor = float(values.mean() + multiplier * values.std())

    share = float((values > floor).mean())
    low, high = SHARE_CLAMP
    if share < low:
        return float(np.quantile(values, 1.0 - low))
    if share > high:
        return float(np.quantile(values, 1.0 - high))
    return floor


def _object_mask(item: dict, geometry, thumb: tuple[int, int]) -> np.ndarray:
    """Which patches sit on the object, mapped exactly as the pointing game maps them."""
    grid_h, grid_w = geometry.grid
    thumb_w, thumb_h = thumb
    scale = item["width"] / thumb_w
    mask = np.zeros(grid_h * grid_w, bool)
    for row in range(grid_h):
        for col in range(grid_w):
            x, y = av.patch_centre(
                row,
                col,
                grid_h,
                grid_w,
                thumb_w,
                thumb_h,
                geometry.input_size,
                geometry.resize_short,
            )
            x, y = x * scale, y * scale
            mask[row * grid_w + col] = any(
                bx <= x < bx + bw and by <= y < by + bh for bx, by, bw, bh in item["boxes"]
            )
    return mask


def _reachable(item: dict, geometry, thumb: tuple[int, int]) -> bool:
    thumb_w, thumb_h = thumb
    left, top, right, bottom = av.crop_box(
        thumb_w, thumb_h, geometry.input_size, geometry.resize_short
    )
    scale = item["width"] / thumb_w
    left, top, right, bottom = (v * scale for v in (left, top, right, bottom))
    return any(
        bx < right and bx + bw > left and by < bottom and by + bh > top
        for bx, by, bw, bh in item["boxes"]
    )


def _summarise(rows: list[dict]) -> dict:
    dice = np.array([r["dice"] for r in rows])
    share = np.array([r["share"] for r in rows])
    area = np.array([r["area"] for r in rows])
    return {
        "n": len(rows),
        "dice": round(float(np.median(dice)), 4),
        "coverage": round(float(np.median([r["coverage"] for r in rows])), 4),
        "precision": round(float(np.median([r["precision"] for r in rows])), 4),
        "share_mean": round(float(share.mean()), 4),
        "share_sd": round(float(share.std()), 5),
        "collapse_rate": round(float((share < COLLAPSE_SHARE).mean()), 4),
        "responsiveness": (
            round(float(np.corrcoef(area, share)[0, 1]), 4) if share.std() > 0 else None
        ),
    }


def _prepare(cache, prefix: str, geometry, items: list[dict], thumbs: dict) -> list[tuple]:
    prepared = []
    for item in items:
        key = f"{prefix}|{item['image_id']}|{item['category']}"
        if key not in cache:
            continue
        thumb = thumbs[item["image_id"]]
        if not _reachable(item, geometry, thumb):
            continue
        prepared.append(
            (item, np.asarray(cache[key], dtype=float), _object_mask(item, geometry, thumb))
        )
    return prepared


def run() -> dict:
    with open(SAMPLE, encoding="utf-8") as handle:
        items = json.load(handle)["items"]

    thumbs: dict[str, tuple[int, int]] = {}
    for item in items:
        key = item["image_id"]
        if key not in thumbs:
            with Image.open(os.path.join(THUMBS, f"{key}.jpg")) as im:
                thumbs[key] = im.size

    families = []
    for name, cache_file, prefix, geometry_key in FAMILIES:
        cache = np.load(os.path.join(RUNS, cache_file))
        geometry = av.GEOMETRIES[geometry_key]
        prepared = _prepare(cache, prefix, geometry, items, thumbs)

        arms = {}
        for arm in ARMS:
            rows: dict[str, list[dict]] = {"tuning": [], "reporting": []}
            for item, values, obj in prepared:
                painted = values > _floor(values, arm)
                if arm.startswith("B") and not np.array_equal(
                    painted, av.display_scale(values) > 0
                ):
                    raise AssertionError(
                        "the adopted arm no longer reproduces the shipped display_scale; "
                        "this script and the renderer have drifted apart"
                    )
                overlap = int((painted & obj).sum())
                denominator = int(painted.sum()) + int(obj.sum())
                rows[item["split"]].append(
                    {
                        "dice": 2 * overlap / denominator if denominator else 0.0,
                        "coverage": overlap / max(int(obj.sum()), 1),
                        "precision": overlap / max(int(painted.sum()), 1),
                        "share": float(painted.mean()),
                        "area": item["area_fraction"],
                    }
                )
            arms[arm] = {split: _summarise(values) for split, values in rows.items()}
        families.append({"family": name, "arms": arms})

    adopted = None
    for arm in sorted(ARMS, key=lambda a: -_pooled_dice(families, a)):
        rows = [f["arms"][arm]["tuning"] for f in families]
        if all(
            row["collapse_rate"] <= MAX_COLLAPSE_RATE
            and row["responsiveness"] is not None
            and row["responsiveness"] >= MIN_RESPONSIVENESS
            for row in rows
        ):
            adopted = arm
            break

    return {
        "rule": (
            "highest median Dice on the tuning split pooled over both families, subject to a "
            "collapse rate <= 1.7% and a painted-share/object-area correlation >= 0.20 on "
            "both; registered before any arm was run"
        ),
        "registration": "reports/metrics/saliency-coverage-preregistration.md",
        "share_clamp": list(SHARE_CLAMP),
        "adopted": adopted,
        "families": families,
    }


def _pooled_dice(families: list, arm: str) -> float:
    return float(np.mean([f["arms"][arm]["tuning"]["dice"] for f in families]))


def main() -> None:
    argparse.ArgumentParser().parse_args()
    payload = run()
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    for family in payload["families"]:
        print(f"\n{family['family']}   (tuning split)")
        print(
            f"  {'arm':<20} {'dice':>6} {'cover':>7} {'prec':>6} "
            f"{'share':>7} {'sd':>7} {'collapse':>9} {'r(area)':>8}"
        )
        for arm, summary in family["arms"].items():
            row = summary["tuning"]
            responsive = "n/a" if row["responsiveness"] is None else f"{row['responsiveness']:+.3f}"
            print(
                f"  {arm:<20} {row['dice']:>6.3f} {row['coverage']:>7.3f} "
                f"{row['precision']:>6.3f} {row['share_mean']:>7.3f} {row['share_sd']:>7.4f} "
                f"{row['collapse_rate']:>9.3f} {responsive:>8}"
            )
    print(f"\nadopted by the registered rule: {payload['adopted']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
