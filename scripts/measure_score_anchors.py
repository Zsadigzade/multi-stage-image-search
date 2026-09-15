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
import image_index  # noqa: E402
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
    syllables = ["ka", "zor", "mib", "tal", "vun", "quep", "dris", "nol", "fex", "wub"]
    out = []
    for _ in range(n):
        words = [
            "".join(rng.choice(syllables) for _ in range(rng.randint(2, 3)))
            for _ in range(rng.randint(1, 3))
        ]
        out.append(" ".join(words))
    return out


# The score a text result's bar scales when ViT-L/14 reranks: stage 1 retrieves the pool
# in ViT-B/32 space from the same HNSW index the engine queries, and each candidate is
# scored by ViT-L/14 text against its stored ViT-L/14 image vector. The top-1 is the best
# of that pool, not of all 5 000 — the quantity actually served.
def _rerank_top1(collection, rerank_collection, retrieval_queries, rerank_queries) -> np.ndarray:
    tops = []
    for b32, l14 in zip(retrieval_queries, rerank_queries, strict=True):
        pool = image_index.query(collection, b32, settings.RETRIEVAL_TOP_K)["ids"][0]
        stored = rerank_collection.get(ids=pool, include=["embeddings"])
        by_id = dict(zip(stored["ids"], stored["embeddings"], strict=True))
        candidates = np.asarray([by_id[i] for i in pool], dtype="float32")
        candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
        tops.append(float((candidates @ l14).max()))
    return np.asarray(tops)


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

    with open(PHRASES, encoding="utf-8") as f:
        phrase_set = json.load(f)
    phrases = [q["text"] for q in phrase_set["queries"]]
    print(f"text: {len(phrases)} real phrases, {N_NONSENSE} nonsense controls")

    phrase_vectors = _encode_text(model, phrases)
    real_top1 = (phrase_vectors @ embeddings.T).max(axis=1)
    junk = _nonsense_queries(N_NONSENSE, rng)
    junk_vectors = _encode_text(model, junk)
    junk_top1 = (junk_vectors @ embeddings.T).max(axis=1)

    rerank = None
    names = {c.name for c in client.list_collections()}
    if settings.RERANK_COLLECTION_NAME in names:
        rerank_collection = client.get_collection(settings.RERANK_COLLECTION_NAME)
        if rerank_collection.count() == count:
            print(f"rerank: {settings.CLIP_RERANK_MODEL} over pools of {settings.RETRIEVAL_TOP_K}")
            rerank_model, _ = clip.load(settings.CLIP_RERANK_MODEL, device="cpu")
            rerank_model.eval()
            rerank = {
                "real": _rerank_top1(
                    collection,
                    rerank_collection,
                    phrase_vectors,
                    _encode_text(rerank_model, phrases),
                ),
                "junk": _rerank_top1(
                    collection, rerank_collection, junk_vectors, _encode_text(rerank_model, junk)
                ),
            }

    image_embeddings, image_model = embeddings, settings.CLIP_RETRIEVAL_MODEL
    if settings.DINOV2_COLLECTION_NAME in {c.name for c in client.list_collections()}:
        dino = client.get_collection(settings.DINOV2_COLLECTION_NAME)
        if dino.count() == count:
            raw = dino.get(limit=count, include=["embeddings"])
            image_embeddings = np.asarray(raw["embeddings"], dtype="float32")
            image_embeddings /= np.linalg.norm(image_embeddings, axis=1, keepdims=True)
            image_model = settings.DINOV2_MODEL

    print(f"image: {N_IMAGE_QUERIES} stored embeddings as queries, space = {image_model}")
    query_rows = rng.sample(range(len(image_embeddings)), N_IMAGE_QUERIES)
    image_top1 = []
    for row in query_rows:
        sims = image_embeddings @ image_embeddings[row]
        sims[row] = -np.inf
        image_top1.append(float(sims.max()))
    image_top1 = np.asarray(image_top1)

    pair_rng = np.random.default_rng(SEED)
    a = pair_rng.integers(0, len(image_embeddings), N_RANDOM_PAIRS)
    b = pair_rng.integers(0, len(image_embeddings), N_RANDOM_PAIRS)
    random_pairs = np.einsum("ij,ij->i", image_embeddings[a], image_embeddings[b])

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
        "image_model": image_model,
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
            "not the measurement. The text anchors describe the CLIP text-image "
            "space and the image anchors describe whichever space actually answers "
            "image queries, which is the DINOv2 collection when one is built."
        ),
    }

    if rerank is not None:
        payload["rerank_anchors"] = {
            settings.CLIP_RERANK_MODEL: {
                "pool": settings.RETRIEVAL_TOP_K,
                "text": {
                    "floor": round(float(np.percentile(rerank["junk"], 50)), 4),
                    "ceiling": round(float(np.percentile(rerank["real"], 99)), 4),
                },
                "distributions": {
                    "text_real_top1": summarise(rerank["real"]),
                    "text_nonsense_top1": summarise(rerank["junk"]),
                },
            }
        }
        payload["rerank_note"] = (
            "When a reranker is loaded, a text result's bar scales its reranker score, "
            "which lives in a different space: ViT-L/14 cosines run lower than ViT-B/32 "
            "ones, and scaled by the ViT-B/32 band every bar read zero. Same definitions "
            "as the text anchors, measured on the score actually served: the reranker's "
            "best score within the ViT-B/32 candidate pool."
        )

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
