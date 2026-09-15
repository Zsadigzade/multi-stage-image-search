#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENCODER_RUN = ROOT / "reports" / "metrics" / "runs" / "browser-text-encoder.json"
DEFAULT_OUT = ROOT / "data" / "pages"


def _adopted_encoder() -> dict:
    run = json.loads(ENCODER_RUN.read_text(encoding="utf-8"))
    adopted = run["adopted"]
    if not adopted:
        raise SystemExit(f"{ENCODER_RUN} adopted no encoder; the site has no text search to ship")
    dtype = adopted.removeprefix("text_model_").removesuffix(".onnx")
    return {"repo": run["repo"], "dtype": dtype}


NO_IMAGE_SPACE = "image queries are not in the browser demo yet"

# Generated here and nowhere else, so a re-export replaces exactly these. The saliency
# maps under maps/ take hours to compute and are left alone.
GENERATED = ("index", "thumbnails")


# Mirrors backend/routes/system.py get_stats, restricted to what the browser runs: no
# reranker, no patch-similarity fallback, no rollout, and an image entry only when an
# image encoder has been adopted for the browser.
def page_stats(
    anchors: dict | None,
    indexed: int,
    text_localisation: dict | None,
    image_localisation: dict | None = None,
    image_model: str | None = None,
) -> dict:
    image = (
        {
            "model": image_model,
            "method": "patch similarity",
            "patch_grid": [16, 16],
            "conditioned_on": "query image",
            "localisation": image_localisation,
        }
        if image_model
        else {
            "model": None,
            "method": None,
            "patch_grid": None,
            "conditioned_on": None,
            "localisation": None,
            "unavailable": NO_IMAGE_SPACE,
        }
    )
    return {
        "indexed_images": indexed,
        "gpu_available": False,
        "runtime": "browser",
        "retrieval_model": "ViT-B/32",
        "rerank_model": None,
        "rerank_mode": "exact-cosine",
        "image_query_model": image_model,
        "image_query_space": "dinov2" if image_model else None,
        "image_query_reason": None if image_model else NO_IMAGE_SPACE,
        "heatmap": {
            "text": {
                "model": "ViT-B/32",
                "method": "gradient x activation",
                "depth_fraction": 0.75,
                "patch_grid": [7, 7],
                "conditioned_on": "text query",
                "localisation": text_localisation,
            },
            "image": image,
        },
        "score_anchors": anchors,
    }


def clear_generated(out: Path) -> None:
    for name in GENERATED:
        if (out / name).exists():
            shutil.rmtree(out / name)


def write_site_index(
    dest: Path, ids: list[str], filenames: list[str], vectors: np.ndarray, stats: dict
) -> None:
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) != len(ids) or len(ids) != len(filenames):
        raise ValueError(
            f"{len(ids)} ids, {len(filenames)} filenames and {vectors.shape} vectors do not line up"
        )
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    index = Path(dest) / "index"
    index.mkdir(parents=True, exist_ok=True)
    unit.astype("<f4").tofile(index / "clip.f32")
    manifest = {
        "ids": ids,
        "filenames": filenames,
        "dim": int(vectors.shape[1]),
        "text_encoder": _adopted_encoder(),
        "stats": stats,
    }
    (index / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the index the static site searches.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    import chromadb
    from config import settings
    from heatmap_quality import load_localisation
    from score_scale import load_anchors

    got = (
        chromadb.PersistentClient(path=settings.DB_PATH)
        .get_collection("images")
        .get(include=["embeddings", "metadatas"])
    )
    rows = sorted(
        zip(got["ids"], got["metadatas"], got["embeddings"], strict=True), key=lambda r: r[0]
    )
    ids = [r[0] for r in rows]
    filenames = [str(r[1].get("filename", r[0])) for r in rows]

    clear_generated(args.out)
    thumbs = args.out / "thumbnails"
    thumbs.mkdir(parents=True)
    for name in filenames:
        shutil.copy2(Path(settings.THUMBNAILS_DIR) / name, thumbs / name)

    write_site_index(
        args.out,
        ids=ids,
        filenames=filenames,
        vectors=np.asarray([r[2] for r in rows]),
        stats=page_stats(load_anchors(), indexed=len(ids), text_localisation=load_localisation()),
    )
    (args.out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"exported {len(ids)} images to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
