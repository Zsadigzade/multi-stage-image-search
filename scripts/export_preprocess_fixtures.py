#!/usr/bin/env python
"""Golden outputs of the backend's DINOv2 preprocessing for the browser port's tests.

The backend's processor is a torchvision uint8 bicubic resize with antialiasing, a
truncating centre crop and a normalisation. Checked before writing this: that recipe
reproduces AutoImageProcessor's pixel_values to 2e-7, and PIL's bicubic, which looks the
same, is off by up to two grey levels on 56 of 60 thumbnails.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "frontend" / "src" / "lib" / "__fixtures__" / "dino-preprocess.json"
SIZES = [(256, 170), (170, 256), (640, 427), (300, 300), (256, 256), (225, 999)]
SAMPLES = [(0, 0, 0), (1, 111, 57), (2, 223, 223), (0, 17, 200), (2, 100, 3)]


# frontend/src/lib/dinoPreprocess.test.js computes the same picture.
def synthetic_image(width: int, height: int) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width]
    rgb = np.stack(
        [(x * 5 + y * 3) % 256, (x * 2 + y * 7 + 60) % 256, (x * x + y * 11) % 256], axis=-1
    )
    return Image.fromarray(rgb.astype(np.uint8))


def main() -> int:
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    mean = np.asarray(processor.image_mean, dtype=np.float32)[:, None, None]
    std = np.asarray(processor.image_std, dtype=np.float32)[:, None, None]
    cases = []
    for width, height in SIZES:
        pixel_values = processor(images=synthetic_image(width, height), return_tensors="pt")
        values = pixel_values["pixel_values"][0].numpy()
        crop = np.clip(np.rint(values * std * 255 + mean * 255), 0, 255).astype(np.uint8)
        assert np.abs((crop.astype(np.float32) / 255 - mean) / std - values).max() < 1e-4
        cases.append(
            {
                "width": width,
                "height": height,
                "crop_sha256": hashlib.sha256(crop.transpose(1, 2, 0).tobytes()).hexdigest(),
                "samples": [[c, y, x, float(values[c, y, x])] for c, y, x in SAMPLES],
            }
        )
    payload = {
        "generated_by": "scripts/export_preprocess_fixtures.py",
        "mean": processor.image_mean,
        "std": processor.image_std,
        "cases": cases,
    }
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT}; torch {torch.__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
