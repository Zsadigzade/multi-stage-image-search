"""Imports ViT-L/14 embeddings into the local ChromaDB as images_vitl14.

The input is the .npz file from notebooks/03_colab_index_vitl14.ipynb. The
notebook saves plain vectors instead of a whole ChromaDB folder on purpose,
because unzipping one over data/chroma_db would overwrite the images collection
that everything else uses. This script only adds a second collection beside it.

After a restart SearchEngine finds the new collection and stage 2 switches from
exact-cosine to vit-l14 mode. Whether that is actually better is a separate
question, and the rule for deciding it was written down beforehand.

    python scripts/import_vitl14.py ~/Downloads/vitl14_val2017.npz
    python scripts/import_vitl14.py vitl14_val2017.npz --replace
"""

import argparse
import os
import sys

import chromadb
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from config import settings

BATCH = 500
EXPECTED_DIM = 768


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", help="export from the ViT-L/14 Colab notebook")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="delete an existing images_vitl14 collection first",
    )
    args = parser.parse_args()

    payload = np.load(args.npz, allow_pickle=False)
    ids = [str(i) for i in payload["ids"]]
    embeddings = payload["embeddings"].astype(np.float32)

    print(f"{args.npz}: {len(ids)} ids, {embeddings.shape}")

    # Every check here is one that would otherwise surface as an unreadable
    # measurement hours later.
    if embeddings.shape != (len(ids), EXPECTED_DIM):
        raise SystemExit(
            f"expected ({len(ids)}, {EXPECTED_DIM}) embeddings, got {embeddings.shape}"
        )
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise SystemExit(f"vectors are not L2-normalised: {norms.min()}..{norms.max()}")

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    base_ids = set(client.get_collection("images").get(include=[])["ids"])

    if set(ids) != base_ids:
        missing, extra = len(base_ids - set(ids)), len(set(ids) - base_ids)
        raise SystemExit(
            "ids do not match the images collection: "
            f"{missing} missing, {extra} unexpected.\n"
            "Reranking scores candidates by id, so a partial collection would "
            "silently fall back to exact cosine for every query."
        )

    name = settings.RERANK_COLLECTION_NAME
    existing = {c.name for c in client.list_collections()}
    if name in existing:
        if not args.replace:
            raise SystemExit(f"{name} already exists; pass --replace to rebuild it")
        client.delete_collection(name)
        print(f"deleted existing {name}")

    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(ids), BATCH):
        collection.add(
            ids=ids[i : i + BATCH],
            embeddings=embeddings[i : i + BATCH].tolist(),
        )
        print(f"  added {min(i + BATCH, len(ids))}/{len(ids)}", end="\r")

    print(f"\n{name}: {collection.count()} embeddings")
    print(f"images:        {len(base_ids)} embeddings (untouched)")
    print(
        "\nStage 2 will switch to vit-l14 mode on the next backend start. "
        "Confirm it from the startup log rather than assuming:\n"
        '  "Reranker ready (ViT-L/14 cross-space scoring)"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
