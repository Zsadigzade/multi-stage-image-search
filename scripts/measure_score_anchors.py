"""Measure the score range the UI should scale against, and write it as data.

The result badge used to print the raw cosine as a percentage. Cross-modal CLIP
cosine does not live on 0..1: text and image embeddings sit in different regions
of the space, so every text query on this index scores somewhere in 0.23..0.34
and a page of ten results spans about 0.01. Rounded to a whole percent, every
card on the page shows the same number, and a nonsense query still shows about
24%, which is not far off a perfect match's 34%.

The fix is to scale against measured anchors rather than against 0..1. This
script measures them, and the frontend reads them from /api/stats, so they are
not magic numbers pasted into a JSX file that quietly become wrong when the index
or the model changes.

Two anchors per mode:

    floor    what "no match" scores. Not zero -- it is whatever the model returns
             for a query with no relationship to anything in the corpus.
    ceiling  what a good match scores. p99 of the real top-1 distribution, so a
             single outlier cannot stretch the scale.

Text and image modes get separate anchors because they are not the same quantity:
image-to-image is within one modality and runs far higher. One shared scale would
make every image search look perfect and every text search look broken.

Usage:
    python scripts/measure_score_anchors.py
"""

from __future__ import annotations

import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb  # noqa: E402
import clip  # noqa: E402
from config import settings  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PHRASES = os.path.join(ROOT, "eval", "phrase_queries_v1.json")
OUT = os.path.join(ROOT, "reports", "metrics", "runs", "score-anchors.json")

SEED = 42
N_NONSENSE = 200
N_IMAGE_QUERIES = 500
N_RANDOM_PAIRS = 5000


def _encode_text(model, texts: list[str]) -> np.ndarray:
    with torch.no_grad():
        tokens = clip.tokenize(texts, truncate=True)
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype("float32")


def _nonsense_queries(n: int, rng: random.Random) -> list[str]:
    """Pronounceable junk, so CLIP tokenises it as words rather than as symbols.

    A string of punctuation would measure the tokeniser's behaviour on garbage.
    What is wanted is the score of a real-looking query that means nothing, which
    is what the floor of the scale should represent.
    """
    syllables = ["ka", "zor", "mib", "tal", "vun", "quep", "dris", "nol", "fex", "wub"]
    out = []
    for _ in range(n):
        words = [
            "".join(rng.choice(syllables) for _ in range(rng.randint(2, 3)))
            for _ in range(rng.randint(1, 3))
        ]
        out.append(" ".join(words))
    return out


def main() -> None:
    rng = random.Random(SEED)
    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_collection("images")
    count = collection.count()
    print(f"index: {count} images")

    stored = collection.get(limit=count, include=["embeddings"])
    embeddings = np.asarray(stored["embeddings"], dtype="float32")
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    model, _ = clip.load(settings.CLIP_RETRIEVAL_MODEL, device="cpu")
    model.eval()

    # --- text mode -------------------------------------------------------
    with open(PHRASES, encoding="utf-8") as f:
        phrase_set = json.load(f)
    phrases = [q["text"] for q in phrase_set["queries"]]
    print(f"text: {len(phrases)} real phrases, {N_NONSENSE} nonsense controls")

    real_top1 = (_encode_text(model, phrases) @ embeddings.T).max(axis=1)
    junk = _nonsense_queries(N_NONSENSE, rng)
    junk_top1 = (_encode_text(model, junk) @ embeddings.T).max(axis=1)

    # --- image mode ------------------------------------------------------
    print(f"image: {N_IMAGE_QUERIES} stored embeddings as queries")
    query_rows = rng.sample(range(len(embeddings)), N_IMAGE_QUERIES)
    image_top1 = []
    for row in query_rows:
        sims = embeddings @ embeddings[row]
        sims[row] = -np.inf  # the query image is excluded from its own results
        image_top1.append(float(sims.max()))
    image_top1 = np.asarray(image_top1)

    pair_rng = np.random.default_rng(SEED)
    a = pair_rng.integers(0, len(embeddings), N_RANDOM_PAIRS)
    b = pair_rng.integers(0, len(embeddings), N_RANDOM_PAIRS)
    random_pairs = np.einsum("ij,ij->i", embeddings[a], embeddings[b])

    def summarise(values: np.ndarray) -> dict:
        return {
            "n": int(values.size),
            "min": round(float(values.min()), 4),
            "p01": round(float(np.percentile(values, 1)), 4),
            "p50": round(float(np.percentile(values, 50)), 4),
            "p99": round(float(np.percentile(values, 99)), 4),
            "max": round(float(values.max()), 4),
        }

    anchors = {
        "text": {
            "floor": round(float(np.percentile(junk_top1, 50)), 4),
            "ceiling": round(float(np.percentile(real_top1, 99)), 4),
        },
        "image": {
            "floor": round(float(np.percentile(random_pairs, 50)), 4),
            "ceiling": round(float(np.percentile(image_top1, 99)), 4),
        },
    }

    payload = {
        "seed": SEED,
        "model": settings.CLIP_RETRIEVAL_MODEL,
        "index_size": count,
        "index_sha256": phrase_set.get("index_sha256"),
        "anchors": anchors,
        "distributions": {
            "text_real_top1": summarise(real_top1),
            "text_nonsense_top1": summarise(junk_top1),
            "image_top1": summarise(image_top1),
            "image_random_pair": summarise(random_pairs),
        },
        "note": (
            "floor is the median score of a query with no match, ceiling is the p99 "
            "of real top-1 scores. A bar scaled between them reads 0 for something "
            "indistinguishable from noise and 100 for as good as this index gets. "
            "The raw cosine is shown alongside because the bar is a reading aid, "
            "not the measurement."
        ),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    print(f"\nwrote {OUT}")
    for mode, a in anchors.items():
        print(f"  {mode:5s} floor {a['floor']:.4f}  ceiling {a['ceiling']:.4f}")
    for name, d in payload["distributions"].items():
        print(f"  {name:22s} p01={d['p01']:.4f} p50={d['p50']:.4f} p99={d['p99']:.4f}")


if __name__ == "__main__":
    main()
