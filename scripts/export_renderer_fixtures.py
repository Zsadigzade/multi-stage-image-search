#!/usr/bin/env python

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import cv2
import numpy as np
from models.attention_viz import (
    COLORMAP,
    GEOMETRIES,
    concentration,
    display_scale,
    drop_speckle,
    is_informative,
    render_overlay,
)
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "frontend" / "src" / "lib" / "__fixtures__" / "renderer.json"
THUMBS = ROOT / "data" / "thumbnails"


# The same picture has to exist on both sides of the comparison without shipping it, so
# it is a formula. frontend/src/lib/heatmapRenderer.test.js computes the same one.
def synthetic_image(width: int, height: int) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width]
    rgb = np.stack([(x * 5 + y * 3) % 256, (x * 2 + y * 7 + 60) % 256, (x * x + y) % 256], axis=-1)
    return Image.fromarray(rgb.astype(np.uint8))


def real_maps() -> dict[str, np.ndarray]:
    from models.clip_encoder import CLIPEncoder
    from models.dino_encoder import DinoEncoder

    clip = CLIPEncoder(model_name="ViT-B/32", device="cpu")
    bus = Image.open(THUMBS / "000000001584.jpg").convert("RGB")
    skate = Image.open(THUMBS / "000000157365.jpg").convert("RGB")
    clip_map, method = clip.explain_query(bus, "a red double decker bus")
    assert method == "clip-query-conditional", method

    dino = DinoEncoder()
    dino_map = dino.patch_similarity(bus, dino.encode_image(skate))
    return {"clip": clip_map, "dino": dino_map}


def case(name: str, width: int, height: int, geometry: str, weights: np.ndarray) -> dict:
    geo = GEOMETRIES[geometry]
    weights = np.asarray(weights, dtype=np.float32).reshape(-1)
    pixels = render_overlay(synthetic_image(width, height), weights, geo)
    return {
        "name": name,
        "width": width,
        "height": height,
        "grid": list(geo.grid),
        "input_size": geo.input_size,
        "resize_short": geo.resize_short,
        "weights": [float(w) for w in weights],
        "concentration": concentration(weights),
        "informative": bool(is_informative(weights)),
        "display": [float(v) for v in drop_speckle(display_scale(weights), geo.grid)],
        "pixels": base64.b64encode(pixels.tobytes()).decode("ascii"),
    }


def main() -> int:
    maps = real_maps()
    rng = np.random.default_rng(7)

    speckle = np.full(256, -0.02, dtype=np.float32)
    speckle[[20, 21, 36, 37, 38]] = [0.4, 0.35, 0.3, 0.33, 0.28]
    speckle[[100, 180, 250]] = [0.2, 0.22, 0.21]

    cases = [
        case("clip bus, landscape thumbnail", 256, 170, "ViT-B/32", maps["clip"]),
        case("dinov2 bus against a skateboard photo, portrait", 170, 256, "dinov2", maps["dino"]),
        case("flat map, square", 64, 64, "ViT-B/32", np.full(49, 0.3)),
        case("speckle islands on dinov2's grid", 96, 72, "dinov2", speckle),
        case("no positive patch, tiny", 40, 30, "ViT-B/32", -rng.random(49)),
        case("noise on clip's grid, odd crop", 131, 97, "ViT-B/32", rng.random(49)),
    ]
    rgb = cv2.cvtColor(COLORMAP, cv2.COLOR_BGR2RGB).reshape(256, 3)
    payload = {
        "generated_by": "scripts/export_renderer_fixtures.py",
        "colormap_rgb": rgb.astype(int).tolist(),
        "cases": cases,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    for c in cases:
        print(
            f"  {c['name']}: informative={c['informative']} concentration={c['concentration']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
