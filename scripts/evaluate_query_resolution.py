"""Does encoding the query the way the product does cost precision?

Protocol: reports/metrics/QUERY_RESOLUTION_PROTOCOL.md, registered before this ran.

`images_dinov2_b14` was built from the 256 px thumbnails. An upload is encoded from
whatever the user sends, so DINOv2 downscales it into the 224 crop where every indexed
vector was upscaled into that crop from a thumbnail. Every existing benchmark here reads
its query vector out of the collection under test, so none of them can see this.

Both arms search the same unmodified collection and differ only in which file the query
vector is computed from. The query set, the seed, the eligible set, the head-category
exclusions and the P@10 definition are imported from evaluate_image_search so the two
cannot drift apart.

    python scripts/evaluate_query_resolution.py --n 500
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.insert(0, os.path.dirname(__file__))

import chromadb  # noqa: E402
from config import settings  # noqa: E402
from evaluate_image_search import (  # noqa: E402
    K,
    POOL,
    RUNS,
    non_head_categories_by_image,
    paired_ci,
    precision,
)
from PIL import Image  # noqa: E402

ORIGINALS = os.path.join(settings.DATA_DIR, "val2017")

ARMS = {
    "thumbnail": settings.THUMBNAILS_DIR,
    "original": ORIGINALS,
}


def _load(directory: str, image_id: str) -> Image.Image:
    path = os.path.join(directory, f"{image_id}.jpg")
    with Image.open(path) as handle:
        image = handle.convert("RGB")
    # What image_intake.load_image_from_bytes does to an upload. COCO originals are
    # under the cap, so this never bites here; it is present so the arm is the
    # product's path and not a tidier one.
    if image.width > settings.MAX_IMAGE_DIMENSION or image.height > settings.MAX_IMAGE_DIMENSION:
        image.thumbnail((settings.MAX_IMAGE_DIMENSION, settings.MAX_IMAGE_DIMENSION))
    return image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.isdir(ORIGINALS):
        raise SystemExit(f"{ORIGINALS} is missing; the protocol requires val2017 originals")

    from models.dino_encoder import DinoEncoder

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_collection("images")
    space = client.get_collection(settings.DINOV2_COLLECTION_NAME)

    indexed = sorted(collection.get(include=[])["ids"])
    by_image, heads = non_head_categories_by_image(set(indexed))
    eligible = sorted(i for i in indexed if by_image[i])

    rng = random.Random(args.seed)
    queries = rng.sample(eligible, min(args.n, len(eligible)))
    print(f"index {len(indexed)} images, eligible {len(eligible)}, queries {len(queries)}")
    print(f"head categories excluded: {', '.join(heads)}")

    encoder = DinoEncoder(model_name=settings.DINOV2_MODEL, device="cpu")

    scores: dict[str, list[float]] = {arm: [] for arm in ARMS}
    self_rank1: dict[str, int] = {arm: 0 for arm in ARMS}
    self_cosine: dict[str, list[float]] = {arm: [] for arm in ARMS}

    started = time.time()
    for n, image_id in enumerate(queries, 1):
        cats = by_image[image_id]
        for arm, directory in ARMS.items():
            embedding = encoder.encode_image(_load(directory, image_id))
            raw = space.query(
                query_embeddings=[embedding.tolist()],
                n_results=POOL,
                include=["distances"],
            )
            ids = raw["ids"][0]
            distances = raw["distances"][0]

            # Diagnostic: the query image is NOT excluded here.
            self_rank1[arm] += int(bool(ids) and ids[0] == image_id)
            if image_id in ids:
                self_cosine[arm].append(1.0 - distances[ids.index(image_id)])

            ranked = [i for i in ids if i != image_id][:K]
            scores[arm].append(precision(ranked, cats, by_image))
        if n % 50 == 0:
            rate = (time.time() - started) / n
            print(
                f"  {n}/{len(queries)}  {rate:.2f} s/query  ~{(len(queries) - n) * rate / 60:.1f} min left",
                flush=True,
            )

    mean = {arm: statistics.mean(values) for arm, values in scores.items()}
    diff, low, high = paired_ci(scores["original"], scores["thumbnail"], args.seed)

    print(f"\nqueries {len(queries)} (seed {args.seed}), K = {K}, pool = {POOL}")
    print(f"{'query encoded from':<24}{'P@10':>8}{'self rank-1':>14}{'self cosine':>14}")
    print("-" * 60)
    for arm in ARMS:
        cos = statistics.mean(self_cosine[arm]) if self_cosine[arm] else float("nan")
        print(
            f"{arm:<24}{mean[arm] * 100:>7.1f}%{100 * self_rank1[arm] / len(queries):>13.1f}%"
            f"{cos:>14.4f}"
        )
    print(
        f"\noriginal - thumbnail: {diff * 100:+.2f} pp, 95% CI [{low * 100:+.2f}, {high * 100:+.2f}]"
    )

    verdict = (
        "rebuild the index from originals"
        if high < 0
        else ("unexpected: originals are better" if low > 0 else "record, do not rebuild")
    )
    print(f"rule says: {verdict}")

    os.makedirs(RUNS, exist_ok=True)
    out = os.path.join(RUNS, "query-resolution.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "protocol": "reports/metrics/QUERY_RESOLUTION_PROTOCOL.md",
                "collection": settings.DINOV2_COLLECTION_NAME,
                "seed": args.seed,
                "k": K,
                "pool": POOL,
                "queries": queries,
                "scores": scores,
                "mean": mean,
                "self_rank1_rate": {a: v / len(queries) for a, v in self_rank1.items()},
                "self_cosine_mean": {
                    a: (statistics.mean(v) if v else None) for a, v in self_cosine.items()
                },
                "difference": {"mean": diff, "ci_low": low, "ci_high": high},
                "verdict": verdict,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
