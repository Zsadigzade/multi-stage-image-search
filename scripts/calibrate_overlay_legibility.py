"""Pick how far the region outside the crop is dimmed, by the rule registered first.

The overlay has been calibrated twice for how much of the crop it paints and never
once against the frame it paints inside. Over 30 val2017 images the region outside the
crop -- which carries nothing about the query, only that the model never looked there --
changed by 63/255 while the saliency changed by 8, across a third to a half of the
picture. A hard-edged bright rectangle in the middle of every overlay is read as the
map, which is what "it points at the wrong region" was.

The rule, the metrics, the arms and the population are fixed in
reports/metrics/overlay-legibility-preregistration.md, committed before this ran.

    python scripts/calibrate_overlay_legibility.py --n 200
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from models import attention_viz as av  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(ROOT, "reports", "metrics", "runs")
THUMBS = os.path.join(ROOT, "data", "thumbnails")
SAMPLE = os.path.join(RUNS, "heatmap-sample.json")
OUT = os.path.join(RUNS, "overlay-legibility.json")

SEED = 42
VISIBLE_DELTA = 16
JPEG_QUALITY = 88

FAMILIES = [
    ("clip gradient x activation, 7x7", "heatmap-saliency-cache.npz", "gradact", "ViT-B/32"),
    (
        "dinov2 patch similarity, 16x16",
        "dino-saliency-cache.npz",
        "dinov2-patch-similarity",
        "dinov2",
    ),
]

ARMS = [0.45, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]

MIN_INK_RATIO = 3.0
MIN_PEAK_DOMINANCE = 0.95
PAINTED_SHARE_RANGE = (0.05, 0.15)


def _jpeg(photo: Image.Image, quality: int = JPEG_QUALITY) -> np.ndarray:
    """The photograph as the renderer would have written it having painted nothing.

    The overlay is delivered as JPEG, so differencing it against the source counts the
    codec as ink. At dim = 1.00 the renderer provably writes the source back unchanged
    outside the crop -- `blended = orig * 1.0` and nothing else touches it -- and the
    first run of this script still scored that arm at a finite ink ratio instead of an
    infinite one, on both families. That was the instrument, not the renderer: 49% of a
    DINOv2 frame lies outside the crop, and q88 noise over half a picture is not small.
    Both sides now carry the same codec, so it cancels.
    """
    buf = io.BytesIO()
    photo.convert("RGB").save(buf, format="JPEG", quality=quality)
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).astype(np.float32)


def _measure(photo: Image.Image, weights: np.ndarray, geometry) -> tuple[float, float, bool, float]:
    """Ink inside the crop, ink outside it, whether the loudest pixel is inside, share painted.

    The boundary stroke is excluded from both regions: it is chrome the rule is not
    about, and counting it would let a thicker stroke buy the ink ratio.
    """
    rendered = np.array(
        Image.open(io.BytesIO(av.generate_heatmap(photo, weights, geometry))).convert("RGB")
    ).astype(np.float32)
    delta = np.abs(rendered - _jpeg(photo)).max(axis=2)

    width, height = photo.size
    left, top, right, bottom = av.crop_box(
        width, height, geometry.input_size, geometry.resize_short
    )

    edge = av.CROP_EDGE_WIDTH
    inside = np.zeros(delta.shape, bool)
    inside[top + edge : bottom - edge, left + edge : right - edge] = True
    outside = np.ones(delta.shape, bool)
    outside[top:bottom, left:right] = False

    interior = delta[inside]
    frame = delta[outside]
    peak_inside = True
    if frame.size:
        peak_inside = float(interior.max(initial=0.0)) >= float(frame.max(initial=0.0))

    return (
        float(interior.sum()),
        float(frame.sum()),
        peak_inside,
        float((interior >= VISIBLE_DELTA).mean()) if interior.size else 0.0,
    )


def run(n: int) -> dict:
    with open(SAMPLE, encoding="utf-8") as handle:
        items = json.load(handle)["items"]
    rng = random.Random(SEED)
    drawn = items[:]
    rng.shuffle(drawn)
    drawn = drawn[:n]

    shipped = av.OUTSIDE_CROP_DIM
    families = []
    try:
        for name, cache_file, prefix, geometry_key in FAMILIES:
            cache = np.load(os.path.join(RUNS, cache_file))
            geometry = av.GEOMETRIES[geometry_key]
            maps = []
            for item in drawn:
                key = f"{prefix}|{item['image_id']}|{item['category']}"
                if key not in cache:
                    continue
                path = os.path.join(THUMBS, f"{item['image_id']}.jpg")
                maps.append((Image.open(path).convert("RGB"), np.asarray(cache[key], dtype=float)))

            arms = {}
            for dim in ARMS:
                av.OUTSIDE_CROP_DIM = dim
                ink_in, ink_out, peaks, shares = [], [], [], []
                for photo, weights in maps:
                    a, b, peak, share = _measure(photo, weights, geometry)
                    ink_in.append(a)
                    ink_out.append(b)
                    peaks.append(peak)
                    shares.append(share)
                ratios = [
                    a / b if b > 0 else float("inf") for a, b in zip(ink_in, ink_out, strict=True)
                ]
                arms[f"{dim:.2f}"] = {
                    "ink_ratio": round(float(np.median(ratios)), 3)
                    if np.isfinite(np.median(ratios))
                    else None,
                    "peak_dominance": round(float(np.mean(peaks)), 4),
                    "painted_share": round(float(np.median(shares)), 4),
                    "frame_delta_per_pixel": round((1.0 - dim) * 255.0, 1),
                }
            families.append({"family": name, "n": len(maps), "arms": arms})
    finally:
        av.OUTSIDE_CROP_DIM = shipped

    adopted = None
    for dim in sorted(ARMS, reverse=True):
        key = f"{dim:.2f}"
        rows = [f["arms"][key] for f in families]
        ok = all(
            (row["ink_ratio"] is None or row["ink_ratio"] >= MIN_INK_RATIO)
            and row["peak_dominance"] >= MIN_PEAK_DOMINANCE
            and PAINTED_SHARE_RANGE[0] <= row["painted_share"] <= PAINTED_SHARE_RANGE[1]
            for row in rows
        )
        if ok:
            adopted = dim
            break

    return {
        "rule": (
            "the largest outside-crop multiplier whose ink ratio reaches 3.0, whose peak "
            "dominance reaches 0.95 and whose painted share stays inside [0.05, 0.15], "
            "on both shipped families; registered before any arm was run"
        ),
        "registration": "reports/metrics/overlay-legibility-preregistration.md",
        "visible_delta": VISIBLE_DELTA,
        "seed": SEED,
        "adopted": adopted,
        "families": families,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    payload = run(args.n)
    os.makedirs(RUNS, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    for family in payload["families"]:
        print(f"\n{family['family']}  n={family['n']}")
        print(
            f"  {'dim':>5}  {'ink ratio':>10}  {'peak in crop':>13}  {'painted':>8}  {'frame d-per-px':>10}"
        )
        for dim, row in family["arms"].items():
            print(
                f"  {dim:>5}  {str(row['ink_ratio']):>10}  {row['peak_dominance']:>13.3f}  "
                f"{row['painted_share']:>8.4f}  {row['frame_delta_per_pixel']:>10.1f}"
            )
    print(f"\nadopted by the registered rule: {payload['adopted']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
