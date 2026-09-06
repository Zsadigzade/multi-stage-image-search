import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb  # noqa: E402
from config import settings  # noqa: E402
from models.dino_encoder import DinoEncoder  # noqa: E402

BATCH = 32
WRITE_EVERY = 256


def _metadata(source_meta: dict, image_id: str) -> dict:
    """Say which file produced the vector, not which file the source collection named.

    The metadata was copied verbatim from the CLIP collection, which was built in Colab
    from val2017 originals, so every row here claimed `/content/coco_val2017/<id>.jpg`
    for a vector computed from a 256 px thumbnail on this laptop. `filename` is kept
    because path resolution needs it; `filepath` now names the file that was actually
    read, and `encoded_from` says what kind of file that was.

    Measured before this was written, under a rule fixed first: encoding the query from
    an original instead of a thumbnail moves P@10 by -0.08 pp, CI [-0.96, +0.76], so the
    thumbnails stay and only the claim about them changes.
    reports/metrics/query-resolution.md
    """
    path = os.path.join(settings.THUMBNAILS_DIR, f"{image_id}.jpg")
    return {
        "filename": source_meta.get("filename", f"{image_id}.jpg"),
        "filepath": os.path.abspath(path),
        "encoded_from": "thumbnail",
    }


def existing_collection(client, name):
    try:
        return client.get_collection(name)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the DINOv2 collection alongside the CLIP one, from the same images."
    )
    parser.add_argument("--collection", default=settings.DINOV2_COLLECTION_NAME)
    parser.add_argument("--model", default=settings.DINOV2_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    source = client.get_collection("images")
    stored = source.get(include=["metadatas"])
    ids = stored["ids"]
    meta = {i: m for i, m in zip(stored["ids"], stored["metadatas"], strict=True)}
    if args.limit:
        ids = ids[: args.limit]
    print(f"source collection: {source.count()} images, indexing {len(ids)}")

    if args.reset and existing_collection(client, args.collection):
        client.delete_collection(args.collection)
        print(f"deleted existing {args.collection}")

    target = client.get_or_create_collection(
        name=args.collection, metadata={"hnsw:space": "cosine"}
    )
    done = set(target.get(include=[])["ids"])
    todo = [i for i in ids if i not in done]
    print(f"{len(done)} already present, {len(todo)} to encode")
    if not todo:
        return

    encoder = DinoEncoder(model_name=args.model, device="cpu")

    pending_ids, pending_vecs, pending_meta = [], [], []
    started = time.time()
    done_count = 0
    for start in range(0, len(todo), BATCH):
        chunk = todo[start : start + BATCH]
        images, kept = [], []
        for image_id in chunk:
            path = os.path.join(settings.THUMBNAILS_DIR, f"{image_id}.jpg")
            if not os.path.isfile(path):
                print(f"  missing thumbnail for {image_id}, skipped")
                continue
            with Image.open(path) as handle:
                images.append(handle.convert("RGB"))
            kept.append(image_id)
        if not kept:
            continue

        vectors = encoder.encode_images_batch(images, batch_size=BATCH)
        pending_ids.extend(kept)
        pending_vecs.extend(v.tolist() for v in vectors)
        pending_meta.extend(_metadata(meta[i], i) for i in kept)
        done_count += len(kept)

        if len(pending_ids) >= WRITE_EVERY or start + BATCH >= len(todo):
            target.add(ids=pending_ids, embeddings=pending_vecs, metadatas=pending_meta)
            pending_ids, pending_vecs, pending_meta = [], [], []
            rate = (time.time() - started) / done_count
            left = (len(todo) - done_count) * rate / 60
            print(
                f"  {done_count}/{len(todo)}  {rate * 1000:.0f} ms/image  ~{left:.1f} min left",
                flush=True,
            )

    print(f"{args.collection}: {target.count()} vectors, {encoder.dim}-D")
    sample = target.get(ids=[todo[0]], include=["embeddings"])["embeddings"][0]
    print(f"norm of one stored vector: {np.linalg.norm(sample):.4f}")


if __name__ == "__main__":
    main()
