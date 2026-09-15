"""Pick the smallest island of painted patches the overlay keeps.

An adaptive floor covers the object and, on a featureless region, dithers: a flat sky's
patch tokens are nearly identical so their similarities sit in a tight band, and wherever
that band straddles the map's own mean, half of them cross the floor at random. Each
survivor upsamples to a discrete tile, so the sky renders as a mosaic of squares while
the animal underneath is drawn correctly.

Rule, arms and gates are registered in reports/metrics/speckle-preregistration.md,
committed before this ran.

    python scripts/measure_speckle.py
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
sys.path.insert(0, os.path.dirname(__file__))

import measure_saliency_coverage as coverage  # noqa: E402
from models import attention_viz as av  # noqa: E402

RUNS = coverage.RUNS
OUT = os.path.join(RUNS, "speckle.json")

ARMS = (0.0, 0.008, 0.012, 0.016)
MAX_DICE_LOSS = 0.01


def _alone_share(painted: np.ndarray, grid: tuple[int, int], connectivity: int = 8) -> float:
    """Share of painted patches that touch no other painted patch."""
    grid_field = painted.reshape(grid).astype(np.uint8)
    total = int(grid_field.sum())
    if total == 0:
        return 0.0
    # Was `(grid_field, 4)`: OpenCV reads that 4 as the labels argument and runs its
    # default eight-connectivity. Spelled out so the code says what was measured.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        grid_field, connectivity=connectivity
    )
    alone = sum(
        int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] < 2
    )
    return alone / total


# The registration says four-connected; the renderer and the adopting run were eight.
# This is drop_speckle with connectivity as a parameter, used only for the counterfactual,
# so the default path keeps measuring the renderer's own function.
def _drop_speckle_with(connectivity: int):
    if connectivity == 8:
        return av.drop_speckle

    def drop(scaled, grid, min_patches=None):
        if min_patches is None:
            min_patches = av.speckle_min_patches(grid)
        field = np.asarray(scaled, dtype=np.float32).reshape(grid)
        if min_patches <= 1 or not (field > 0).any():
            return field.reshape(-1)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (field > 0).astype(np.uint8), connectivity=connectivity
        )
        keep = stats[:, cv2.CC_STAT_AREA] >= min_patches
        keep[0] = False
        keep[labels.reshape(-1)[int(np.argmax(field))]] = True
        return np.where(keep[labels], field, 0.0).astype(np.float32).reshape(-1)

    return drop


def run(connectivity: int = 8) -> dict:
    drop_speckle = _drop_speckle_with(connectivity)
    with open(coverage.SAMPLE, encoding="utf-8") as handle:
        items = json.load(handle)["items"]

    thumbs: dict[str, tuple[int, int]] = {}
    for item in items:
        key = item["image_id"]
        if key not in thumbs:
            with Image.open(os.path.join(coverage.THUMBS, f"{key}.jpg")) as im:
                thumbs[key] = im.size

    families = []
    for name, cache_file, prefix, geometry_key in coverage.FAMILIES:
        cache = np.load(os.path.join(RUNS, cache_file))
        geometry = av.GEOMETRIES[geometry_key]
        prepared = coverage._prepare(cache, prefix, geometry, items, thumbs)

        arms = {}
        for arm in ARMS:
            rows: dict[str, list[dict]] = {"tuning": [], "reporting": []}
            peak_moved = 0
            for item, values, obj in prepared:
                scaled = drop_speckle(
                    av.display_scale(values),
                    geometry.grid,
                    min_patches=av.speckle_min_patches(geometry.grid, arm),
                )
                if scaled.max() > 0 and int(np.argmax(scaled)) != int(np.argmax(values)):
                    peak_moved += 1
                painted = scaled > 0
                overlap = int((painted & obj).sum())
                denominator = int(painted.sum()) + int(obj.sum())
                rows[item["split"]].append(
                    {
                        "dice": 2 * overlap / denominator if denominator else 0.0,
                        "coverage": overlap / max(int(obj.sum()), 1),
                        "precision": overlap / max(int(painted.sum()), 1),
                        "share": float(painted.mean()),
                        "alone": _alone_share(painted, geometry.grid, connectivity),
                        "area": item["area_fraction"],
                    }
                )

            summary = {}
            for split, values in rows.items():
                summary[split] = {
                    "n": len(values),
                    "dice": round(float(np.median([r["dice"] for r in values])), 4),
                    "coverage": round(float(np.median([r["coverage"] for r in values])), 4),
                    "precision": round(float(np.median([r["precision"] for r in values])), 4),
                    "share_mean": round(float(np.mean([r["share"] for r in values])), 4),
                    "alone_mean": round(float(np.mean([r["alone"] for r in values])), 4),
                }
            summary["peaks_moved"] = peak_moved
            summary["min_patches"] = av.speckle_min_patches(geometry.grid, arm)
            arms[f"{arm:.3f}"] = summary
        families.append({"family": name, "arms": arms})

    shipped = {f["family"]: f["arms"]["0.000"]["tuning"]["dice"] for f in families}
    adopted = None
    for arm in sorted(ARMS, reverse=True):
        if arm == 0.0:
            continue
        rows = [(f, f["arms"][f"{arm:.3f}"]) for f in families]
        if all(
            row["tuning"]["dice"] >= shipped[family["family"]] - MAX_DICE_LOSS
            and row["peaks_moved"] == 0
            for family, row in rows
        ):
            adopted = arm
            break

    return {
        "rule": (
            "the largest minimum-island share of the grid whose median Dice on the tuning "
            "split stays within 0.01 of no removal on both families and which moves no "
            "drawn peak; units registered before this run, gates carried over unchanged"
        ),
        "registration": "reports/metrics/speckle-preregistration.md",
        "max_dice_loss": MAX_DICE_LOSS,
        "adopted": adopted,
        "families": families,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--connectivity",
        type=int,
        choices=(4, 8),
        default=8,
        help="8 is what the renderer draws; 4 is the registration's wording, run as a check",
    )
    args = parser.parse_args()
    payload = run(args.connectivity)
    out = OUT
    if args.connectivity != 8:
        # Only the counterfactual is labelled, so the adopting run's file stays byte-identical.
        payload["connectivity"] = args.connectivity
        out = OUT.replace(".json", "-four-connected.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    for family in payload["families"]:
        print(f"\n{family['family']}   (tuning split)")
        print(
            f"  {'share':>7} {'patches':>8} {'dice':>6} {'cover':>7} {'prec':>6} "
            f"{'share':>7} {'alone':>7} {'peaks moved':>12}"
        )
        for arm, summary in family["arms"].items():
            row = summary["tuning"]
            print(
                f"  {arm:>7} {summary['min_patches']:>8} {row['dice']:>6.3f} {row['coverage']:>7.3f} "
                f"{row['precision']:>6.3f} {row['share_mean']:>7.3f} "
                f"{row['alone_mean']:>7.3f} {summary['peaks_moved']:>12}"
            )
    print(f"\nadopted by the registered rule: {payload['adopted']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
