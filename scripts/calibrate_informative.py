"""Re-measure the concentration threshold that decides whether a map is drawn.

The rule is the one already registered for this constant and is not renegotiated
here: MIN_CONCENTRATION is the smallest 0.5 step that refuses at least 95% of the
map family independently measured at chance. That family is CLIP's unconditional
attention rollout -- 51.0% hit against a 50.4% random-patch control on large
objects, i.e. a random patch.

Two other families are measured for context only and cannot move the constant:
the query-conditional CLIP maps the gate is supposed to accept, and DINOv2 patch
similarity against an unrelated query image.

    python scripts/calibrate_informative.py --n 400
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import settings  # noqa: E402
from models.attention_viz import TOP_PATCHES, concentration  # noqa: E402

REFUSAL_TARGET = 0.95
STEPS = [round(1.0 + 0.5 * i, 1) for i in range(19)]

QUERIES = [
    "a dog",
    "a cat",
    "a pizza",
    "a red bus",
    "a person riding a horse",
    "a laptop on a desk",
    "a giraffe",
    "a bathroom sink",
    "a person skiing",
    "a clock tower",
]

RUNS = os.path.join(os.path.dirname(__file__), "..", "reports", "metrics", "runs")
OUT = os.path.join(RUNS, "informative-threshold.json")


def _sample(n: int, seed: int) -> list[str]:
    names = sorted(os.listdir(settings.THUMBNAILS_DIR))
    random.Random(seed).shuffle(names)
    return [os.path.join(settings.THUMBNAILS_DIR, name) for name in names[:n]]


def _smallest_step_refusing(scores: list[float]) -> float | None:
    values = np.asarray(scores, dtype=float)
    for step in STEPS:
        if float((values < step).mean()) >= REFUSAL_TARGET:
            return step
    return None


def _summary(name: str, scores: list[float], threshold: float) -> dict:
    values = np.asarray(scores, dtype=float)
    return {
        "family": name,
        "n": int(values.size),
        "refused_at_threshold": round(float((values < threshold).mean()), 4),
        "quantiles": {
            q: round(float(np.quantile(values, p)), 3)
            for q, p in (("p05", 0.05), ("p50", 0.5), ("p95", 0.95))
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from models.clip_encoder import CLIPEncoder

    clip_encoder = CLIPEncoder(settings.CLIP_RETRIEVAL_MODEL)
    paths = _sample(args.n, args.seed)

    chance: list[float] = []
    conditional: list[float] = []
    for i, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        chance.append(concentration(clip_encoder.get_image_attention(image)))
        query = QUERIES[i % len(QUERIES)]
        conditional.append(
            concentration(clip_encoder.get_query_conditional_attention(image, query))
        )
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(paths)}")

    dino: list[float] = []
    try:
        from models.dino_encoder import DinoEncoder

        dino_encoder = DinoEncoder(settings.DINOV2_MODEL)
        others = _sample(args.n, args.seed + 1)
        for path, other in zip(paths, others, strict=True):
            if os.path.basename(path) == os.path.basename(other):
                continue
            image = Image.open(path).convert("RGB")
            reference = dino_encoder.encode_image(Image.open(other).convert("RGB"))
            dino.append(concentration(dino_encoder.patch_similarity(image, reference)))
    except Exception as exc:  # pragma: no cover - context only
        print(f"DINOv2 context family skipped: {exc}")

    threshold = _smallest_step_refusing(chance)
    if threshold is None:
        print("No step in the grid refuses 95% of the chance family.")
        return 1

    payload = {
        "rule": (
            "the smallest 0.5 step refusing at least 95% of the family independently "
            "measured at chance"
        ),
        "statistic": (
            f"top-{TOP_PATCHES} share of the map's positive mass, over the share a flat "
            "map of the same grid would give them"
        ),
        "chance_family": "clip unconditional attention rollout",
        "threshold": threshold,
        "families": [
            _summary("clip unconditional (chance)", chance, threshold),
            _summary("clip query-conditional (accept)", conditional, threshold),
        ],
        "seed": args.seed,
    }
    if dino:
        payload["families"].append(
            _summary("dinov2 against an unrelated query image (context)", dino, threshold)
        )

    os.makedirs(RUNS, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"\nthreshold {threshold}")
    for row in payload["families"]:
        print(
            f"  {row['family']:48} n={row['n']:4}  refused {100 * row['refused_at_threshold']:5.1f}%"
            f"  median {row['quantiles']['p50']}"
        )
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
