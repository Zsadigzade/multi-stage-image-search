"""
Measure text-to-image retrieval accuracy on the local index.

Follows the method in notebooks/02_evaluate_pipeline.ipynb — sample one COCO
caption per indexed image, query the index with it, and check where that image
lands — but runs against the local ChromaDB instead of Colab. No GPU is needed:
only the text encoder runs, and the image embeddings are already indexed.

It also reports whether stage 2 changes anything. Both rankings come from the
same candidate pool, so the comparison isolates the effect of exact re-scoring
over ChromaDB's approximate order.

    python scripts/evaluate_retrieval.py                 # 1000 queries
    python scripts/evaluate_retrieval.py --n 0           # every indexed image
    python scripts/evaluate_retrieval.py --seed 7

Requires data/annotations_raw/annotations/captions_val2017.json — download from
http://images.cocodataset.org/annotations/annotations_trainval2017.zip
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb
import numpy as np
import torch

import clip
from config import settings

CAPTIONS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "annotations_raw",
    "annotations", "captions_val2017.json",
)
CANDIDATE_POOL = 50          # matches RETRIEVAL_TOP_K; also bounds MRR
TOP_K_LIST = [1, 5, 10]


def load_pairs(indexed_ids: set[str], n: int, seed: int) -> list[tuple[str, str]]:
    """One randomly chosen caption per indexed image."""
    with open(CAPTIONS_PATH, encoding="utf-8") as f:
        coco = json.load(f)

    captions_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        captions_by_image[ann["image_id"]].append(ann["caption"])

    stem_by_image = {
        img["id"]: os.path.splitext(img["file_name"])[0] for img in coco["images"]
    }

    rng = random.Random(seed)
    pairs = []
    for image_id, captions in captions_by_image.items():
        stem = stem_by_image.get(image_id)
        if stem in indexed_ids:
            pairs.append((rng.choice(captions), stem))

    rng.shuffle(pairs)
    return pairs if n <= 0 else pairs[:n]


def encode_captions(model, device, captions: list[str], batch_size: int = 256):
    """Encode every caption once, in batches — far faster than one at a time."""
    out = []
    for i in range(0, len(captions), batch_size):
        tokens = clip.tokenize(captions[i : i + batch_size], truncate=True).to(device)
        with torch.no_grad():
            features = model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        out.append(features.cpu().float().numpy())
        print(f"  encoded {min(i + batch_size, len(captions))}/{len(captions)}", end="\r")
    print()
    return np.concatenate(out, axis=0)


def score(ranked: list[str], truth: str) -> dict:
    result = {f"recall@{k}": float(truth in ranked[:k]) for k in TOP_K_LIST}
    result["mrr"] = 1.0 / (ranked.index(truth) + 1) if truth in ranked else 0.0
    return result


def summarise(rows: list[dict]) -> dict:
    return {key: statistics.mean(r[key] for r in rows) for key in rows[0]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="queries to run; 0 = all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.isfile(CAPTIONS_PATH):
        print(f"missing {CAPTIONS_PATH}", file=sys.stderr)
        return 1

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_collection("images")
    indexed_ids = set(collection.get(include=[])["ids"])
    print(f"index: {len(indexed_ids)} images")

    pairs = load_pairs(indexed_ids, args.n, args.seed)
    print(f"evaluating {len(pairs)} caption-image pairs (seed {args.seed})\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(settings.CLIP_RETRIEVAL_MODEL, device=device)
    model.eval()
    print(f"CLIP {settings.CLIP_RETRIEVAL_MODEL} on {device}")

    captions = [c for c, _ in pairs]
    t0 = time.time()
    embeddings = encode_captions(model, device, captions)
    print(f"encoded {len(captions)} captions in {time.time() - t0:.1f}s\n")

    stage1_rows, stage2_rows = [], []
    reordered = 0
    t0 = time.time()

    for i, (_, truth) in enumerate(pairs):
        raw = collection.query(
            query_embeddings=[embeddings[i].tolist()],
            n_results=CANDIDATE_POOL,
            include=["embeddings"],
        )
        ids = raw["ids"][0]
        stage1_rows.append(score(ids, truth))

        # Stage 2: exact cosine over the same candidates.
        candidates = np.array(raw["embeddings"][0], dtype=np.float32)
        candidates /= np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-8
        exact = candidates @ embeddings[i]
        rescored = [ids[j] for j in np.argsort(-exact)]
        stage2_rows.append(score(rescored, truth))
        if rescored[:10] != ids[:10]:
            reordered += 1

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pairs)}", end="\r")

    elapsed = time.time() - t0
    print(f"\nqueried in {elapsed:.1f}s ({elapsed / len(pairs) * 1000:.1f} ms/query)\n")

    stage1, stage2 = summarise(stage1_rows), summarise(stage2_rows)

    print(f"{'metric':<12}{'stage 1':>12}{'+ stage 2':>12}")
    print("-" * 36)
    for key in [f"recall@{k}" for k in TOP_K_LIST] + ["mrr"]:
        fmt = (lambda v: f"{v * 100:.1f}%") if key.startswith("recall") else (lambda v: f"{v:.4f}")
        print(f"{key:<12}{fmt(stage1[key]):>12}{fmt(stage2[key]):>12}")

    print(
        f"\nstage 2 changed the top 10 for {reordered}/{len(pairs)} queries "
        f"({reordered / len(pairs) * 100:.1f}%)"
    )
    print(f"MRR is computed over a {CANDIDATE_POOL}-candidate pool; misses score 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
