from __future__ import annotations

import argparse
import collections
import json
import os
import re
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ANNOTATIONS_ZIP = os.path.join(ROOT, "data", "annotations_raw", "annotations_trainval2017.zip")
RUNS = os.path.join(ROOT, "reports", "metrics", "runs")
OUT = os.path.join(RUNS, "corpus-scope.json")

WORD = re.compile(r"[a-z]{3,}")

PAGE_SIZES = (10, 24, 50)

STOPWORDS = frozenset(
    """the and for with that this there their they are was were has have had not but
    some very near next onto into from over under above below between while when
    where which who whom whose what how why its his her him she him our your yours
    mine theirs then than these those been being does did done doing will would could
    should shall may might must can cannot about after before during against among
    around because been both each either few more most other others same such only own
    out off down up all any one two three four five six seven eight nine ten""".split()
)


def _load(member: str) -> dict:
    with zipfile.ZipFile(ANNOTATIONS_ZIP) as z:
        return json.loads(z.read(member))


def captions_by_image() -> dict[int, list[str]]:
    caps = _load("annotations/captions_val2017.json")
    by_image: dict[int, list[str]] = collections.defaultdict(list)
    for row in caps["annotations"]:
        by_image[row["image_id"]].append(row["caption"].lower())
    return by_image


def category_names() -> list[str]:
    instances = _load("annotations/instances_val2017.json")
    return sorted(c["name"].lower() for c in instances["categories"])


def annotated_coverage() -> dict[str, int]:
    instances = _load("annotations/instances_val2017.json")
    names = {c["id"]: c["name"].lower() for c in instances["categories"]}
    seen: dict[str, set[int]] = collections.defaultdict(set)
    for ann in instances["annotations"]:
        if ann.get("iscrowd"):
            continue
        seen[names[ann["category_id"]]].add(ann["image_id"])
    return {name: len(images) for name, images in seen.items()}


def mention_coverage(by_image: dict[int, list[str]], terms: list[str]) -> dict[str, int]:
    return {
        term: sum(1 for caps in by_image.values() if any(term in c for c in caps)) for term in terms
    }


def vocabulary_coverage(by_image: dict[int, list[str]]) -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    for caps in by_image.values():
        words = set()
        for caption in caps:
            words.update(WORD.findall(caption))
        counts.update(words - STOPWORDS)
    return counts


def percentiles(values: list[int], total: int) -> dict:
    if not values:
        return {}
    ordered = sorted(values)

    def at(p: float) -> float:
        return round(100 * ordered[min(len(ordered) - 1, int(p * len(ordered)))] / total, 4)

    return {
        "n": len(ordered),
        "p10_pct": at(0.10),
        "median_pct": at(0.50),
        "p90_pct": at(0.90),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure how much of the served corpus each searchable subject occupies."
    )
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()

    by_image = captions_by_image()
    total = len(by_image)
    categories = category_names()

    annotated = annotated_coverage()
    category_mentions = mention_coverage(by_image, categories)
    vocabulary = vocabulary_coverage(by_image)

    category_tokens = {w for name in categories for w in WORD.findall(name)}
    outside = {w: n for w, n in vocabulary.items() if w not in category_tokens}

    payload = {
        "corpus": "MS-COCO val2017",
        "images": total,
        "captions": sum(len(c) for c in by_image.values()),
        "categories": len(categories),
        "distinct_caption_words": len(vocabulary),
        "inside_the_80_categories": percentiles(list(category_mentions.values()), total),
        "outside_the_80_categories": percentiles(list(outside.values()), total),
        "annotated_category_coverage": percentiles(list(annotated.values()), total),
        "words_reaching_a_full_page": {
            str(k): sum(1 for n in outside.values() if n >= k) for k in PAGE_SIZES
        },
        "outside_words_total": len(outside),
        "widest_categories": sorted(
            ({"term": t, "images": n} for t, n in annotated.items()),
            key=lambda r: -r["images"],
        )[:5],
        "widest_outside_words": sorted(
            ({"term": t, "images": n} for t, n in outside.items()),
            key=lambda r: (-r["images"], r["term"]),
        )[:10],
    }

    os.makedirs(RUNS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    inside = payload["inside_the_80_categories"]
    out = payload["outside_the_80_categories"]
    print(f"{payload['corpus']}: {total} images, {payload['captions']} captions")
    print(
        f"  the 80 categories       n={inside['n']:5d}  median {inside['median_pct']:7.4f}% of the corpus"
    )
    print(
        f"  every other noun        n={out['n']:5d}  median {out['median_pct']:7.4f}% of the corpus"
    )
    print(f"  ratio of the medians    {inside['median_pct'] / max(out['median_pct'], 1e-9):.0f}x")
    print()
    for k in PAGE_SIZES:
        reached = payload["words_reaching_a_full_page"][str(k)]
        print(
            f"  words outside the 80 appearing in >= {k:2d} images: "
            f"{reached:5d} of {payload['outside_words_total']} "
            f"({100 * reached / payload['outside_words_total']:.1f}%)"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
