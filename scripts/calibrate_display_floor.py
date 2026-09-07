"""SUPERSEDED on 2026-09-07 by scripts/measure_saliency_coverage.py.

The constant this chooses no longer exists. A fixed share is a rank, so it kept the
same number of patches whatever the map said -- 20 of 256 on every DINOv2 map in the
benchmark population -- and an overlay that paints a constant area cannot cover an
object. Kept runnable because runs/display-floor.json is a committed number and the
README undertakes that every committed number can be re-derived.

Measure how much of the crop the overlay actually paints, per map.

The floor the overlay is scaled from was a multiple of the map's own standard
deviation. That is a statement about a map's shape, not about how much of it gets
painted, and the two families have very different shapes: CLIP's gradient x
activation reaches 5 sigma, DINOv2's patch similarity often only 1.5, so the same
1.5 sigma floor leaves DINOv2 a sliver of dynamic range and the overlay comes out
invisible on a picture the gate has already judged to localise.

The rule is registered here before the numbers are read: DISPLAY_SHARE is the
0.5-percentage-point step nearest the mean share the 1.5 sigma floor paints,
pooled over the two shipped families, so the change preserves total ink and only
removes the per-map collapse.

Both families are read from the caches the published localisation runs were scored
from, so this measures the maps that were actually reported on.

    python scripts/calibrate_display_floor.py
"""

from __future__ import annotations

import json
import os

import numpy as np

MIN_DISPLAY_SIGMA = 1.5

RUNS = os.path.join(os.path.dirname(__file__), "..", "reports", "metrics", "runs")
OUT = os.path.join(RUNS, "display-floor.json")

FAMILIES = [
    ("clip gradient x activation, 7x7", "heatmap-saliency-cache.npz", "gradact"),
    ("dinov2 patch similarity, 16x16", "dino-saliency-cache.npz", "dinov2-patch-similarity"),
]

INVISIBLE = 0.02


def _sigma_share(values: np.ndarray) -> float:
    floor = values.mean() + MIN_DISPLAY_SIGMA * values.std()
    return float((values > floor).mean())


def main() -> int:
    rows = []
    pooled: list[float] = []

    for name, filename, arm in FAMILIES:
        path = os.path.join(RUNS, filename)
        if not os.path.isfile(path):
            print(f"missing {path}")
            return 1
        cache = np.load(path)
        shares = [
            _sigma_share(np.asarray(cache[key], dtype=float))
            for key in cache.files
            if key.startswith(f"{arm}|")
        ]
        pooled.extend(shares)
        values = np.asarray(shares)
        rows.append(
            {
                "family": name,
                "n": int(values.size),
                "mean_share": round(float(values.mean()), 4),
                "p05_share": round(float(np.quantile(values, 0.05)), 4),
                "p50_share": round(float(np.median(values)), 4),
                "invisible_rate": round(float((values < INVISIBLE).mean()), 4),
            }
        )

    mean_share = float(np.mean(pooled))
    chosen = round(round(mean_share * 200) / 200, 3)

    payload = {
        "rule": (
            "the 0.5-percentage-point step nearest the mean share the "
            f"{MIN_DISPLAY_SIGMA} sigma floor paints, pooled over both shipped families"
        ),
        "invisible_threshold": INVISIBLE,
        "pooled_mean_share": round(mean_share, 4),
        "display_share": chosen,
        "families": rows,
    }

    os.makedirs(RUNS, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    for row in rows:
        print(
            f"  {row['family']:34} n={row['n']:5}  mean {100 * row['mean_share']:5.1f}%"
            f"  p05 {100 * row['p05_share']:5.1f}%"
            f"  under {100 * INVISIBLE:.0f}% of the crop: {100 * row['invisible_rate']:5.1f}%"
        )
    print(f"\npooled mean {100 * mean_share:.2f}% -> DISPLAY_SHARE {chosen}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
