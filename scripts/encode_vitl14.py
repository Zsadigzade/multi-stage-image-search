"""Encode the corpus with CLIP ViT-L/14, from the val2017 originals, into an .npz.

PART1_PROTOCOL section 6 fixes the confound control this obeys: the ViT-L/14 encoding
must run over the originals, because the B/32 collection it will be compared against was
encoded from originals in Colab. Encoding L/14 from the 256 px thumbnails would confound
the experiment permanently and make a null result unreadable.

The output is the same .npz shape the Colab notebook was to produce, so it goes into the
index through scripts/import_vitl14.py unchanged -- that script validates the ids, the
dimensionality and the L2 norms before writing, and this one does not reimplement any of
it.

    python scripts/encode_vitl14.py --out data/vitl14_val2017.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb  # noqa: E402
from config import settings  # noqa: E402

ORIGINALS = os.path.join(settings.DATA_DIR, "val2017")
BATCH = 16


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(settings.DATA_DIR, "vitl14_val2017.npz"))
    parser.add_argument("--model", default=settings.CLIP_RERANK_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    if not os.path.isdir(ORIGINALS):
        raise SystemExit(f"{ORIGINALS} is missing; section 6 requires the originals")

    import torch

    torch.set_num_threads(args.threads)

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    ids = sorted(client.get_collection("images").get(include=[])["ids"])
    if args.limit:
        ids = ids[: args.limit]

    missing = [i for i in ids if not os.path.isfile(os.path.join(ORIGINALS, f"{i}.jpg"))]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(ids)} indexed images have no original on disk "
            f"(first: {missing[0]}). The arm would not cover the same corpus."
        )

    from models.clip_encoder import CLIPEncoder

    encoder = CLIPEncoder(model_name=args.model)
    print(f"{args.model} on {encoder.device}, encoding {len(ids)} originals")

    vectors: list[np.ndarray] = []
    started = time.time()
    for start in range(0, len(ids), BATCH):
        chunk = ids[start : start + BATCH]
        images = []
        for image_id in chunk:
            with Image.open(os.path.join(ORIGINALS, f"{image_id}.jpg")) as handle:
                images.append(handle.convert("RGB"))
        vectors.append(encoder.encode_images_batch(images, batch_size=BATCH))
        done = start + len(chunk)
        if done % (BATCH * 10) == 0 or done == len(ids):
            rate = (time.time() - started) / done
            print(
                f"  {done}/{len(ids)}  {rate * 1000:.0f} ms/image  "
                f"~{(len(ids) - done) * rate / 60:.1f} min left",
                flush=True,
            )

    embeddings = np.concatenate(vectors).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"embeddings {embeddings.shape}, norms {norms.min():.4f}..{norms.max():.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, ids=np.array(ids), embeddings=embeddings)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
    print("next: python scripts/import_vitl14.py " + args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
