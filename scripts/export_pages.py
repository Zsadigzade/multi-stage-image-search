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


def page_stats(anchors: dict | None, indexed: int) -> dict:
    return {
        "indexed_images": indexed,
        "gpu_available": False,
        "runtime": "browser",
        "retrieval_model": "ViT-B/32",
        "rerank_model": None,
        "rerank_mode": "exact-cosine",
        "image_query_model": None,
        "image_query_space": None,
        "image_query_reason": "not in the browser demo yet",
        "heatmap": None,
        "score_anchors": anchors,
    }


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

    if args.out.exists():
        shutil.rmtree(args.out)
    thumbs = args.out / "thumbnails"
    thumbs.mkdir(parents=True)
    for name in filenames:
        shutil.copy2(Path(settings.THUMBNAILS_DIR) / name, thumbs / name)

    write_site_index(
        args.out,
        ids=ids,
        filenames=filenames,
        vectors=np.asarray([r[2] for r in rows]),
        stats=page_stats(load_anchors(), indexed=len(ids)),
    )
    (args.out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"exported {len(ids)} images to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
