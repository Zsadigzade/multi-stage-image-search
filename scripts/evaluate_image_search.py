"""
Measure image-to-image retrieval on the local index.

`search_image` and `search_image_url` have shipped unmeasured. There is no prior
number to beat and no human-authored ground truth for "images like this one", so
the protocol here is weaker than the text one and says so.

Protocol (reports/metrics/PART1_PROTOCOL.md section 10):

- Query with a held-out image's own stored embedding, then drop it from its own
  results — otherwise rank 1 is always the query itself and P@10 is inflated.
- A result counts as relevant when it shares at least one COCO category with the
  query image, excluding the head categories (`person`, `chair`, `car`, ...).
  Sharing `person` is true of over half the corpus and would say nothing.
- Report P@10 against the same statistic under **random ranking** over the same
  query images. Without that control the number cannot be read: on a corpus where
  a third of images share some category, a P@10 of 0.4 could be skill or could be
  the base rate.

    python scripts/evaluate_image_search.py
    python scripts/evaluate_image_search.py --n 500 --seed 7
"""

import argparse
import hashlib
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.insert(0, os.path.dirname(__file__))

import chromadb
import numpy as np
from build_query_set import HEAD_THRESHOLD, images_by_category, load_instances
from config import settings

POOL = 50
K = 10


def non_head_categories_by_image(indexed: set[str]) -> dict[str, set[str]]:
    """image id -> its categories, with the head categories removed."""
    per_category = images_by_category(load_instances(), indexed)
    heads = {n for n, ids in per_category.items() if len(ids) > HEAD_THRESHOLD}
    by_image: dict[str, set[str]] = {i: set() for i in indexed}
    for name, ids in per_category.items():
        if name in heads:
            continue
        for image_id in ids:
            by_image[image_id].add(name)
    return by_image, sorted(heads)


def precision(ranked: list[str], query_cats: set[str], by_image: dict) -> float:
    hits = sum(1 for r in ranked[:K] if by_image.get(r, set()) & query_cats)
    return hits / K


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="query images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_collection("images")
    indexed = sorted(collection.get(include=[])["ids"])
    index_hash = hashlib.sha256("\n".join(indexed).encode()).hexdigest()
    print(f"index: {len(indexed)} images, sha256 {index_hash[:16]}")

    by_image, heads = non_head_categories_by_image(set(indexed))
    print(f"head categories excluded from relevance: {', '.join(heads)}")

    # An image with no non-head category has no definable ground truth here, so
    # it cannot be a query. Reporting how many were dropped is part of the result.
    eligible = sorted(i for i in indexed if by_image[i])
    print(f"eligible query images: {len(eligible)}/{len(indexed)}")

    rng = random.Random(args.seed)
    queries = rng.sample(eligible, min(args.n, len(eligible)))

    stored = collection.get(ids=queries, include=["embeddings"])
    embedding_by_id = dict(zip(stored["ids"], stored["embeddings"], strict=True))

    retrieved_scores, random_scores = [], []
    for image_id in queries:
        embedding = np.asarray(embedding_by_id[image_id], dtype=np.float32)
        raw = collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=POOL,
            include=[],
        )
        ranked = [i for i in raw["ids"][0] if i != image_id][:K]

        control = rng.sample([i for i in indexed if i != image_id], K)

        cats = by_image[image_id]
        retrieved_scores.append(precision(ranked, cats, by_image))
        random_scores.append(precision(control, cats, by_image))

    retrieved = statistics.mean(retrieved_scores)
    control = statistics.mean(random_scores)

    print(f"\nqueries: {len(queries)} (seed {args.seed}), K = {K}, pool = {POOL}")
    print(f"{'condition':<24}{'P@10':>8}")
    print("-" * 32)
    print(f"{'image search':<24}{retrieved * 100:>7.1f}%")
    print(f"{'random ranking':<24}{control * 100:>7.1f}%")
    print(f"{'ratio':<24}{retrieved / control if control else float('inf'):>7.1f}x")
    print(
        "\nrelevance = shares at least one non-head COCO category with the query "
        "image.\nThis ground truth is derived, not authored: it is weaker evidence "
        "than the\ntext benchmarks, and the random control is what makes the "
        "number readable."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
