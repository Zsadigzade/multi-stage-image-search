"""
Image indexing pipeline: scan local images → encode with CLIP → store in ChromaDB.

Run once after putting images in data/images/:
    python pipeline.py

Or pass a custom path:
    python pipeline.py --images /path/to/images --batch-size 32
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import chromadb
import numpy as np
from PIL import Image
from tqdm import tqdm

# Allow running as a script
sys.path.insert(0, os.path.dirname(__file__))
from config import settings
from models.clip_encoder import CLIPEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def find_images(root: str) -> list[Path]:
    root_path = Path(root)
    images = [
        p for p in root_path.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file()
    ]
    return sorted(images)


def generate_thumbnail(image_path: Path, thumb_dir: str, size: tuple[int, int]) -> None:
    thumb_path = Path(thumb_dir) / image_path.name
    if thumb_path.exists():
        return
    try:
        with Image.open(image_path) as img:
            img.thumbnail(size, Image.LANCZOS)
            img.convert("RGB").save(thumb_path, "JPEG", quality=85)
    except Exception as exc:
        logger.warning(f"Could not create thumbnail for {image_path.name}: {exc}")


def index_images(
    images_dir: str | None = None,
    batch_size: int = 32,
    skip_existing: bool = True,
):
    images_dir = images_dir or settings.IMAGES_DIR
    image_paths = find_images(images_dir)

    if not image_paths:
        logger.error(
            f"No images found in {images_dir}. "
            "Put your COCO images (or any .jpg/.png) in data/images/ and re-run."
        )
        return

    logger.info(f"Found {len(image_paths)} images in {images_dir}")

    # --- Setup ChromaDB ---
    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_or_create_collection(
        name="images",
        metadata={"hnsw:space": "cosine"},
    )

    # --- Skip already-indexed images ---
    if skip_existing and collection.count() > 0:
        existing_ids = set(collection.get(include=[])["ids"])
        image_paths = [p for p in image_paths if p.stem not in existing_ids]
        logger.info(f"{len(image_paths)} new images to index (skipping existing).")

    if not image_paths:
        logger.info("Nothing to index — all images already in DB.")
        return

    # --- Load CLIP ---
    encoder = CLIPEncoder(model_name=settings.CLIP_RETRIEVAL_MODEL)

    # --- Process in batches ---
    os.makedirs(settings.THUMBNAILS_DIR, exist_ok=True)
    total = 0

    for i in tqdm(range(0, len(image_paths), batch_size), desc="Indexing batches"):
        batch_paths = image_paths[i : i + batch_size]

        images_pil: list[Image.Image] = []
        valid_paths: list[Path] = []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                images_pil.append(img)
                valid_paths.append(p)
            except Exception as exc:
                logger.warning(f"Skipping {p.name}: {exc}")

        if not images_pil:
            continue

        try:
            embeddings: np.ndarray = encoder.encode_images_batch(images_pil, batch_size=batch_size)
        except Exception as exc:
            logger.error(f"Batch encoding failed: {exc}")
            continue

        ids = [p.stem for p in valid_paths]
        metadatas = [
            {"filename": p.name, "filepath": str(p.resolve())} for p in valid_paths
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

        # Generate thumbnails
        for p in valid_paths:
            generate_thumbnail(p, settings.THUMBNAILS_DIR, settings.THUMBNAIL_SIZE)

        total += len(valid_paths)

    logger.info(f"Done. Indexed {total} new images. Total in DB: {collection.count()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index images into ChromaDB")
    parser.add_argument("--images", default=None, help="Path to images directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-skip", action="store_true", help="Re-index all images")
    args = parser.parse_args()

    index_images(
        images_dir=args.images,
        batch_size=args.batch_size,
        skip_existing=not args.no_skip,
    )
