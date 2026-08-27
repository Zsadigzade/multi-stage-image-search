#!/usr/bin/env python3
"""Indexes images on this computer instead of in Colab.

Much slower without a GPU. For a big dataset like COCO use the Colab notebook
notebooks/01_colab_index_coco.ipynb instead.

    python scripts/index_images.py                             # data/images/
    python scripts/index_images.py --images /path/to/photos    # another folder
    python scripts/index_images.py --no-skip                   # redo everything
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import argparse

from pipeline import index_images

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=None, help="Path to images folder")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (lower = less RAM, default 16 for CPU)",
    )
    parser.add_argument(
        "--no-skip", action="store_true", help="Re-index all images even if already in DB"
    )
    args = parser.parse_args()

    print("Starting local indexing...")
    print("💡 Tip: For large datasets (1000+ images), use the Google Colab notebook instead.")
    print()

    index_images(
        images_dir=args.images,
        batch_size=args.batch_size,
        skip_existing=not args.no_skip,
    )
