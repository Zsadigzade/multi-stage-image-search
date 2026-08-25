"""
Build the short-phrase retrieval benchmark from COCO instance annotations.

The existing evaluator scores full COCO captions against a single correct image.
The product receives short phrases and many images are legitimately relevant to
one, so this benchmark uses set-valued ground truth: an image is relevant to a
category query when its instance annotations contain that category.

Relevant sets are wildly uneven in val2017 -- `person` covers 2693 of the 5000
indexed images and `toaster` covers 8 -- so queries are split into strata that
are never pooled, and recall is not reported at all (see the metrics protocol in
reports/metrics/PART1_PROTOCOL.md, section 3).

Reads instances_val2017.json straight out of the annotations archive; nothing
needs to be extracted or downloaded. Relevant sets are intersected with the ids
actually present in ChromaDB, so a query can never be scored against an image the
index does not hold.

    python scripts/build_query_set.py
    python scripts/build_query_set.py --out eval/phrase_queries_v2.json --seed 7
"""
import argparse
import hashlib
import io
import itertools
import json
import os
import random
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb
from config import settings

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
ARCHIVE = os.path.join(
    REPO_ROOT, "data", "annotations_raw", "annotations_trainval2017.zip"
)
MEMBER = "annotations/instances_val2017.json"
DEFAULT_OUT = os.path.join(REPO_ROOT, "eval", "phrase_queries_v1.json")

# Stratum boundaries, in indexed images. Below MIN_RELEVANT a category has too
# few relevant images for P@10 to behave (a perfect ranker cannot fill the top
# 10); above HEAD_THRESHOLD the query is so common that random ranking already
# scores well, which is worth reporting separately rather than averaging in.
MIN_RELEVANT = 10
HEAD_THRESHOLD = 200

# Co-occurrence band for pair queries. Small enough that P@10 is discriminative,
# large enough that the top 10 can plausibly be filled.
PAIR_MIN, PAIR_MAX = 5, 60
N_PAIRS = 240


def load_instances() -> dict:
    if not os.path.isfile(ARCHIVE):
        raise SystemExit(
            f"missing {ARCHIVE}\n"
            "download from http://images.cocodataset.org/annotations/"
            "annotations_trainval2017.zip"
        )
    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open(MEMBER) as handle:
            return json.load(io.TextIOWrapper(handle, encoding="utf-8"))


def images_by_category(instances: dict, indexed: set[str]) -> dict[str, set[str]]:
    """Category name -> set of indexed image ids carrying that category."""
    names = {c["id"]: c["name"] for c in instances["categories"]}
    per_category: dict[str, set[str]] = {name: set() for name in names.values()}
    for ann in instances["annotations"]:
        stem = f"{ann['image_id']:012d}"
        if stem in indexed:
            per_category[names[ann["category_id"]]].add(stem)
    return per_category


def build_queries(per_category: dict[str, set[str]], seed: int) -> list[dict]:
    rng = random.Random(seed)
    queries: list[dict] = []

    singles = sorted(
        name
        for name, ids in per_category.items()
        if MIN_RELEVANT <= len(ids) <= HEAD_THRESHOLD
    )
    heads = sorted(
        name for name, ids in per_category.items() if len(ids) > HEAD_THRESHOLD
    )

    for name in singles:
        queries.append(
            {
                "id": f"single:{name}",
                "text": name,
                "stratum": "single",
                "categories": [name],
                "relevant": sorted(per_category[name]),
            }
        )

    for name in heads:
        queries.append(
            {
                "id": f"head:{name}",
                "text": name,
                "stratum": "head",
                "categories": [name],
                "relevant": sorted(per_category[name]),
            }
        )

    # Pairs are drawn from every category, heads included: what bounds the
    # difficulty of a pair query is how often the two co-occur, not how common
    # either one is on its own.
    candidates = []
    for a, b in itertools.combinations(sorted(per_category), 2):
        shared = per_category[a] & per_category[b]
        if PAIR_MIN <= len(shared) <= PAIR_MAX:
            candidates.append((a, b, sorted(shared)))

    chosen = candidates if len(candidates) <= N_PAIRS else rng.sample(candidates, N_PAIRS)
    for a, b, shared in sorted(chosen):
        queries.append(
            {
                # Conjunction, not a relation: the ground truth records that both
                # objects are present, never how they are arranged. Phrasing the
                # query "a dog on a couch" would claim more than it can check.
                # Stored without articles so the prompt templates in
                # CLIPEncoder.encode_text can wrap it without doubling them.
                "id": f"pair:{a}+{b}",
                "text": f"{a} and {b}",
                "stratum": "pair",
                "categories": [a, b],
                "relevant": shared,
            }
        )

    return queries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    indexed = sorted(client.get_collection("images").get(include=[])["ids"])
    index_hash = hashlib.sha256("\n".join(indexed).encode()).hexdigest()
    print(f"index: {len(indexed)} images, sha256 {index_hash[:16]}")

    per_category = images_by_category(load_instances(), set(indexed))
    queries = build_queries(per_category, args.seed)

    counts: dict[str, int] = {}
    for q in queries:
        counts[q["stratum"]] = counts.get(q["stratum"], 0) + 1

    payload = {
        "version": 1,
        "generated_by": "scripts/build_query_set.py",
        "seed": args.seed,
        "source": f"{os.path.relpath(ARCHIVE, REPO_ROOT)}::{MEMBER}",
        "index_size": len(indexed),
        "index_sha256": index_hash,
        "rules": {
            "relevance": (
                "an image is relevant to a query when its COCO instance "
                "annotations contain every category named by the query"
            ),
            "strata": {
                "single": f"one category, {MIN_RELEVANT} <= |R| <= {HEAD_THRESHOLD}",
                "pair": f"two co-occurring categories, {PAIR_MIN} <= |R| <= {PAIR_MAX}",
                "head": f"one category, |R| > {HEAD_THRESHOLD}",
            },
            "never_pooled": (
                "strata are reported separately; relevant-set sizes span two "
                "orders of magnitude and a pooled mean would track difficulty "
                "rather than ranking quality"
            ),
            "metrics": "P@5, P@10, hit@1 -- recall is not reported, see protocol 3.4",
        },
        "counts": counts,
        "queries": queries,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=False)
        f.write("\n")

    for stratum in ("single", "pair", "head"):
        sizes = [len(q["relevant"]) for q in queries if q["stratum"] == stratum]
        if sizes:
            print(
                f"  {stratum:<7} {len(sizes):>4} queries, "
                f"|R| min {min(sizes)} median {sorted(sizes)[len(sizes) // 2]} "
                f"max {max(sizes)}"
            )
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
