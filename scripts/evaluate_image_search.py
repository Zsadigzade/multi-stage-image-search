import argparse
import hashlib
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.insert(0, os.path.dirname(__file__))

import chromadb  # noqa: E402
import numpy as np  # noqa: E402
from build_query_set import HEAD_THRESHOLD, images_by_category, load_instances  # noqa: E402
from config import settings  # noqa: E402

POOL = 50
K = 10
RUNS = os.path.join(os.path.dirname(__file__), "..", "reports", "metrics", "runs")
BOOTSTRAP = 10_000

SPACES = {
    "clip": "images",
    "dinov2": settings.DINOV2_COLLECTION_NAME,
}


def non_head_categories_by_image(indexed: set[str]) -> dict[str, set[str]]:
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


def paired_ci(a: list[float], b: list[float], seed: int) -> tuple[float, float, float]:
    """Bootstrap CI on the per-query difference a - b, resampled in pairs."""
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(diffs), size=(BOOTSTRAP, len(diffs)))
    means = diffs[draws].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(first: str, second: str, seed: int) -> int:
    runs = {}
    for name in (first, second):
        path = os.path.join(RUNS, f"image-to-image-{name}.json")
        if not os.path.isfile(path):
            raise SystemExit(f"missing {path}; run --space {name} first")
        runs[name] = json.load(open(path, encoding="utf-8"))

    a, b = runs[second], runs[first]
    if a["queries"] != b["queries"]:
        raise SystemExit("the two runs used different query images; the comparison is void")
    if a["index_sha256"] != b["index_sha256"]:
        raise SystemExit("the two runs saw different indexes; the comparison is void")

    mean, lo, hi = paired_ci(a["scores"], b["scores"], seed)
    print(f"paired over {len(a['queries'])} query images, {BOOTSTRAP} bootstrap resamples\n")
    print(
        f"{first:<12}P@10 {statistics.mean(b['scores']) * 100:>6.1f}%   control {b['control'] * 100:>5.1f}%"
    )
    print(
        f"{second:<12}P@10 {statistics.mean(a['scores']) * 100:>6.1f}%   control {a['control'] * 100:>5.1f}%"
    )
    print(f"\n{second} - {first}: {mean * 100:+.1f} pp  95% CI [{lo * 100:+.1f}, {hi * 100:+.1f}]")

    beats = statistics.mean(a["scores"]) > statistics.mean(b["scores"])
    excludes_zero = lo > 0 or hi < 0
    same_control = abs(a["control"] - b["control"]) < 5e-4
    print("\nacceptance rule, reports/metrics/DINOV2_PROTOCOL.md")
    print(f"  1. beats the other arm            {'PASS' if beats else 'FAIL'}")
    print(f"  2. paired CI excludes zero        {'PASS' if excludes_zero else 'FAIL'}")
    print(f"  3. control unchanged              {'PASS' if same_control else 'FAIL'}")
    print(f"\n  verdict: {'SHIP' if beats and excludes_zero and same_control else 'DOES NOT SHIP'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure image-to-image search on the local index, against a random control."
    )
    parser.add_argument("--n", type=int, default=500, help="query images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--space", choices=sorted(SPACES), default="clip")
    parser.add_argument("--compare", nargs=2, metavar=("FIRST", "SECOND"))
    args = parser.parse_args()

    if args.compare:
        return compare(args.compare[0], args.compare[1], args.seed)

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_collection("images")
    query_collection = client.get_collection(SPACES[args.space])
    indexed = sorted(collection.get(include=[])["ids"])
    index_hash = hashlib.sha256("\n".join(indexed).encode()).hexdigest()
    print(f"index: {len(indexed)} images, sha256 {index_hash[:16]}")

    by_image, heads = non_head_categories_by_image(set(indexed))
    print(f"head categories excluded from relevance: {', '.join(heads)}")

    eligible = sorted(i for i in indexed if by_image[i])
    print(f"eligible query images: {len(eligible)}/{len(indexed)}")

    rng = random.Random(args.seed)
    queries = rng.sample(eligible, min(args.n, len(eligible)))

    missing = set(queries) - set(query_collection.get(ids=queries, include=[])["ids"])
    if missing:
        raise SystemExit(
            f"{len(missing)} of the {len(queries)} query images are not in "
            f"{SPACES[args.space]}; the arms would not share a query set"
        )

    stored = query_collection.get(ids=queries, include=["embeddings"])
    embedding_by_id = dict(zip(stored["ids"], stored["embeddings"], strict=True))
    print(f"query space: {SPACES[args.space]} ({len(embedding_by_id[queries[0]])}-D)")

    retrieved_scores, random_scores = [], []
    for image_id in queries:
        embedding = np.asarray(embedding_by_id[image_id], dtype=np.float32)
        raw = query_collection.query(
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

    os.makedirs(RUNS, exist_ok=True)
    out = os.path.join(RUNS, f"image-to-image-{args.space}.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "space": args.space,
                "collection": SPACES[args.space],
                "seed": args.seed,
                "k": K,
                "pool": POOL,
                "index_sha256": index_hash,
                "queries": queries,
                "scores": retrieved_scores,
                "control": control,
                "mean": retrieved,
            },
            handle,
            indent=1,
        )
    print(f"\nper-query scores written to {os.path.relpath(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
