"""Measure how hard the overlay marks what it paints, not how much of it it paints.

Every earlier calibration asked about extent. `overlay-visibility.json` defines a pixel
as visible when it changes by 16/255 and adopted the simplest ramp that *reaches* that,
so the overlay sits on the threshold of detectability: the median painted pixel changes
by 17.0. And because INFERNO's lower range is near-black, the median painted patch lands
on colormap index 49 and reads as a shadow rather than a colour -- 60% of the painted
region ends up darker than the photograph. A metric counting the magnitude of a change
cannot tell a shadow from a colour.

Rule, arms and gates are registered in
reports/metrics/overlay-intensity-preregistration.md, committed before this ran.

    python scripts/measure_overlay_intensity.py --n 200
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import settings  # noqa: E402
from models import attention_viz as av  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "reports", "metrics", "runs")
OUT = os.path.join(RUNS, "overlay-intensity.json")

VISIBLE_DELTA = 16
MIN_PHOTO_SURVIVAL = 0.5
TIE_BAND = 1.0

FAMILIES = [
    ("clip gradient x activation, 7x7", "heatmap-saliency-cache.npz", "gradact", "ViT-B/32"),
    (
        "dinov2 patch similarity, 16x16",
        "dino-saliency-cache.npz",
        "dinov2-patch-similarity",
        "dinov2",
    ),
]

ALPHAS = (0.45, 0.60, 0.75)
FLOORS = (0, 96, 128)

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _saturation(image: np.ndarray) -> np.ndarray:
    return image.max(axis=2) - image.min(axis=2)


def _measure(photo: Image.Image, weights: np.ndarray, geometry, alpha, floor) -> dict:
    rendered = np.array(
        Image.open(
            io.BytesIO(
                av.generate_heatmap(photo, weights, geometry, alpha=alpha, colormap_floor=floor)
            )
        ).convert("RGB")
    ).astype(np.float32)
    original = np.array(photo.convert("RGB")).astype(np.float32)

    width, height = photo.size
    left, top, right, bottom = av.crop_box(
        width, height, geometry.input_size, geometry.resize_short
    )
    inside_r = rendered[top:bottom, left:right]
    inside_o = original[top:bottom, left:right]

    scaled = av.drop_speckle(av.display_scale(weights), geometry.grid)
    field = np.clip(
        cv2.resize(
            scaled.reshape(geometry.grid).astype(np.float32),
            (right - left, bottom - top),
            interpolation=cv2.INTER_CUBIC,
        ),
        0.0,
        1.0,
    )
    painted = field > 0
    if not painted.any():
        return {}

    delta = np.abs(inside_r - inside_o).max(axis=2)
    luma_r = inside_r @ LUMA
    luma_o = inside_o @ LUMA
    background = ~painted

    return {
        "colour_lift": float(
            np.median(_saturation(inside_r)[painted] - _saturation(inside_o)[painted])
        ),
        "mark_strength": float(np.median(delta[painted])),
        "photo_survival": float(luma_r[painted].std() / max(float(luma_o[painted].std()), 1e-6)),
        "background_quiet": float(np.median(delta[background])) if background.any() else 0.0,
    }


def run(n: int) -> dict:
    families = []
    for name, cache_file, prefix, geometry_key in FAMILIES:
        cache = np.load(os.path.join(RUNS, cache_file))
        geometry = av.GEOMETRIES[geometry_key]
        keys = [k for k in cache.files if k.startswith(f"{prefix}|")][:n]

        photos = []
        for key in keys:
            path = os.path.join(settings.THUMBNAILS_DIR, f"{key.split('|')[1]}.jpg")
            if os.path.isfile(path):
                photos.append(
                    (Image.open(path).convert("RGB"), np.asarray(cache[key], dtype=float))
                )

        arms = {}
        for alpha in ALPHAS:
            for floor in FLOORS:
                rows = [
                    row
                    for photo, weights in photos
                    if (row := _measure(photo, weights, geometry, alpha, floor))
                ]
                arms[f"alpha={alpha:.2f} lo={floor}"] = {
                    key: round(float(np.median([r[key] for r in rows])), 3) for key in rows[0]
                }
        families.append({"family": name, "n": len(photos), "arms": arms})

    shipped = f"alpha={ALPHAS[0]:.2f} lo={FLOORS[0]}"

    def passes(label: str) -> bool:
        return all(
            family["arms"][label]["photo_survival"] >= MIN_PHOTO_SURVIVAL
            and family["arms"][label]["background_quiet"] < VISIBLE_DELTA
            for family in families
        )

    def lift(label: str) -> float:
        return float(np.mean([f["arms"][label]["colour_lift"] for f in families]))

    eligible = [
        (alpha, floor)
        for alpha in ALPHAS
        for floor in FLOORS
        if passes(f"alpha={alpha:.2f} lo={floor}")
    ]
    adopted = None
    if eligible:
        best = max(lift(f"alpha={a:.2f} lo={f}") for a, f in eligible)
        # Ties within the band go to the smaller alpha, then the smaller floor.
        within = sorted(
            (a, f) for a, f in eligible if lift(f"alpha={a:.2f} lo={f}") >= best - TIE_BAND
        )
        if best > lift(shipped):
            adopted = {"alpha": within[0][0], "colormap_floor": within[0][1]}

    return {
        "rule": (
            "the highest median colour lift pooled over both families, subject to photo "
            f"survival >= {MIN_PHOTO_SURVIVAL} and background quiet < {VISIBLE_DELTA} on "
            "both; ties within 1.0 go to the smaller alpha then the smaller colormap floor"
        ),
        "registration": "reports/metrics/overlay-intensity-preregistration.md",
        "visible_delta": VISIBLE_DELTA,
        "adopted": adopted,
        "families": families,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    payload = run(parser.parse_args().n)

    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    for family in payload["families"]:
        print(f"\n{family['family']}  n={family['n']}")
        print(
            f"  {'arm':<22} {'colour lift':>11} {'mark':>6} {'photo left':>11} {'background':>11}"
        )
        for label, row in family["arms"].items():
            flag = ""
            if row["photo_survival"] < MIN_PHOTO_SURVIVAL:
                flag = "  photo gone"
            elif row["background_quiet"] >= VISIBLE_DELTA:
                flag = "  background painted"
            print(
                f"  {label:<22} {row['colour_lift']:>11.1f} {row['mark_strength']:>6.1f} "
                f"{row['photo_survival']:>11.2f} {row['background_quiet']:>11.1f}{flag}"
            )
    print(f"\nadopted by the registered rule: {payload['adopted']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
