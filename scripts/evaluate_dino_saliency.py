from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from models.attention_viz import GEOMETRIES, crop_box, patch_centre  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ANNOTATIONS_ZIP = os.path.join(ROOT, "data", "annotations_raw", "annotations_trainval2017.zip")
ANNOTATIONS_MEMBER = "annotations/instances_val2017.json"
THUMBS = os.path.join(ROOT, "data", "thumbnails")
RUNS = os.path.join(ROOT, "reports", "metrics", "runs")
SAMPLE_PATH = os.path.join(RUNS, "heatmap-sample.json")
CACHE_PATH = os.path.join(RUNS, "dino-saliency-cache.npz")

SEED = 42
RESAMPLES = 10_000
EXEMPLAR_MARGIN = 0.10

CLIP = GEOMETRIES["ViT-B/32"]
DINO = GEOMETRIES["dinov2"]

ARMS = {
    "a": ("clip-unconditional", CLIP, "CLIP attention, no query, 7x7"),
    "b": ("dinov2-patch-similarity", DINO, "DINOv2 patches against the query's CLS summary"),
    "c": ("dinov2-patch-correspondence", DINO, "DINOv2 patches against the query's patches"),
}


def load_sample() -> dict:
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        return json.load(f)


def thumb_path(image_id: str) -> str:
    return os.path.join(THUMBS, f"{image_id}.jpg")


def build_exemplar_ranking() -> dict[str, list[tuple[str, list[float]]]]:
    with zipfile.ZipFile(ANNOTATIONS_ZIP) as z:
        data = json.loads(z.read(ANNOTATIONS_MEMBER))

    sizes = {img["id"]: (img["width"], img["height"]) for img in data["images"]}
    names = {c["id"]: c["name"] for c in data["categories"]}
    have_thumb = {os.path.splitext(f)[0] for f in os.listdir(THUMBS) if f.lower().endswith(".jpg")}

    by_category: dict[str, list[tuple[float, str, list[float]]]] = defaultdict(list)
    boxes: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for ann in data["annotations"]:
        if ann.get("iscrowd"):
            continue
        boxes[ann["image_id"]][ann["category_id"]].append(ann["bbox"])

    for image_id, per_category in boxes.items():
        key = f"{image_id:012d}"
        if key not in have_thumb:
            continue
        width, height = sizes[image_id]
        for category_id, bboxes in per_category.items():
            largest = max(bboxes, key=lambda b: b[2] * b[3])
            fraction = min(1.0, sum(b[2] * b[3] for b in bboxes) / (width * height))
            by_category[names[category_id]].append((fraction, key, largest))

    ranking: dict[str, list[tuple[str, list[float]]]] = {}
    for category, entries in by_category.items():
        entries.sort(key=lambda row: (-row[0], row[1]))
        ranking[category] = [(key, box) for _, key, box in entries]
    return ranking


def exemplar_for(ranking: dict, category: str, target_id: str) -> tuple[str, list[float]] | None:
    for image_id, box in ranking.get(category, []):
        if image_id != target_id:
            return image_id, box
    return None


def _scaled_crop(image_id: str, box: list[float], full_size: tuple[int, int]) -> Image.Image:
    image = Image.open(thumb_path(image_id)).convert("RGB")
    thumb_w, thumb_h = image.size
    full_w, full_h = full_size

    sx, sy = thumb_w / full_w, thumb_h / full_h
    x, y, w, h = box
    mx, my = w * EXEMPLAR_MARGIN, h * EXEMPLAR_MARGIN

    left = max(0, int((x - mx) * sx))
    top = max(0, int((y - my) * sy))
    right = min(thumb_w, int((x + w + mx) * sx))
    bottom = min(thumb_h, int((y + h + my) * sy))

    if right - left < 8 or bottom - top < 8:
        return image
    return image.crop((left, top, right, bottom))


def full_sizes() -> dict[str, tuple[int, int]]:
    with zipfile.ZipFile(ANNOTATIONS_ZIP) as z:
        data = json.loads(z.read(ANNOTATIONS_MEMBER))
    return {f"{img['id']:012d}": (img["width"], img["height"]) for img in data["images"]}


def compute_arm(arm: str) -> None:
    variant, _, _ = ARMS[arm]
    sample = load_sample()
    cache = dict(np.load(CACHE_PATH)) if os.path.isfile(CACHE_PATH) else {}

    todo = [
        item
        for item in sample["items"]
        if f"{variant}|{item['image_id']}|{item['category']}" not in cache
    ]
    if not todo:
        print(f"{variant}: already cached")
        return

    started = time.time()

    if arm == "a":
        from models.clip_encoder import CLIPEncoder

        encoder = CLIPEncoder(model_name="ViT-B/32", device="cpu")
        for n, item in enumerate(todo, 1):
            image = Image.open(thumb_path(item["image_id"])).convert("RGB")
            key = f"{variant}|{item['image_id']}|{item['category']}"
            cache[key] = np.asarray(encoder.get_image_attention(image), dtype=np.float32)
            _tick(n, len(todo), started, variant)
    else:
        from models.dino_encoder import DinoEncoder

        encoder = DinoEncoder()
        ranking = build_exemplar_ranking()
        sizes = full_sizes()
        exemplar_cache: dict[str, np.ndarray] = {}

        for n, item in enumerate(todo, 1):
            chosen = exemplar_for(ranking, item["category"], item["image_id"])
            if chosen is None:
                continue
            exemplar_id, box = chosen
            cache_key = f"{arm}|{item['category']}|{exemplar_id}"
            if cache_key not in exemplar_cache:
                crop = _scaled_crop(exemplar_id, box, sizes[exemplar_id])
                exemplar_cache[cache_key] = (
                    encoder.patch_tokens(crop) if arm == "c" else encoder.encode_image(crop)
                )

            image = Image.open(thumb_path(item["image_id"])).convert("RGB")
            key = f"{variant}|{item['image_id']}|{item['category']}"
            cache[key] = np.asarray(
                encoder.patch_similarity(image, exemplar_cache[cache_key]), dtype=np.float32
            )
            _tick(n, len(todo), started, variant)

    np.savez_compressed(CACHE_PATH, **cache)
    print(f"cached {len(todo)} maps for {variant}")


def _tick(n: int, total: int, started: float, variant: str) -> None:
    if n % 100 == 0 or n == total:
        rate = (time.time() - started) / n
        print(f"  {variant} {n}/{total}  {rate * 1000:.0f} ms/map", flush=True)


def _argmax_point(cam: np.ndarray, item: dict, geometry) -> tuple[float, float]:
    grid_h, grid_w = geometry.grid
    grid = cam.reshape(grid_h, grid_w)
    row, col = np.unravel_index(int(np.argmax(grid)), grid.shape)

    with Image.open(thumb_path(item["image_id"])) as im:
        tw, th = im.size

    x, y = patch_centre(
        row, col, grid_h, grid_w, tw, th, geometry.input_size, geometry.resize_short
    )
    scale = item["width"] / tw
    return x * scale, y * scale


def _in_any_box(x: float, y: float, boxes: list) -> bool:
    return any(bx <= x < bx + bw and by <= y < by + bh for bx, by, bw, bh in boxes)


def _reachable(item: dict, geometry) -> bool:
    with Image.open(thumb_path(item["image_id"])) as im:
        tw, th = im.size

    left, top, right, bottom = crop_box(tw, th, geometry.input_size, geometry.resize_short)
    scale = item["width"] / tw
    left, top, right, bottom = (v * scale for v in (left, top, right, bottom))

    return any(
        bx < right and bx + bw > left and by < bottom and by + bh > top
        for bx, by, bw, bh in item["boxes"]
    )


def _top3_mass(cam: np.ndarray) -> float:
    positive = cam[cam > 0]
    total = float(positive.sum())
    if total <= 0:
        return 0.0
    return round(float(np.sort(positive)[-3:].sum()) / total, 4)


def _concentration(cam: np.ndarray) -> float:
    positive = cam[cam > 0]
    if positive.size == 0 or positive.sum() <= 0:
        return 0.0
    top = min(3, positive.size)
    share = float(np.sort(positive)[-top:].sum() / positive.sum())
    return round(share / (top / positive.size), 4)


def score_arm(arm: str) -> dict:
    variant, geometry, description = ARMS[arm]
    compute_arm(arm)

    sample = load_sample()
    cache = dict(np.load(CACHE_PATH))
    results = []

    for item in sample["items"]:
        key = f"{variant}|{item['image_id']}|{item['category']}"
        if key not in cache:
            continue
        cam = cache[key]
        x, y = _argmax_point(cam, item, geometry)
        results.append(
            {
                "image_id": item["image_id"],
                "category": item["category"],
                "stratum": item["stratum"],
                "split": item["split"],
                "hit": bool(_in_any_box(x, y, item["boxes"])),
                "x": round(x, 1),
                "y": round(y, 1),
                "reachable_a": _reachable(item, CLIP),
                "reachable_b": _reachable(item, DINO),
                "all_negative": bool(cam.max() <= 0),
                "top3_mass": _top3_mass(cam),
                "concentration": _concentration(cam),
            }
        )

    payload = {
        "arm": arm,
        "variant": variant,
        "grid": list(geometry.grid),
        "resize_short": geometry.resize_short,
        "description": description,
        "items": results,
    }
    out = os.path.join(RUNS, f"dino-saliency-arm{arm}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    print(f"\narm {arm} -- {description}")
    _report(results, sample["random_patch_control"])
    print(f"wrote {out}")
    return payload


def _report(results: list[dict], controls: dict) -> None:
    for split in ("tuning", "reporting"):
        rows = [r for r in results if r["split"] == split]
        if not rows:
            continue
        print(f"  {split}:")
        for stratum in ("small", "medium", "large"):
            items = [r for r in rows if r["stratum"] == stratum]
            if not items:
                continue
            hit = 100 * sum(r["hit"] for r in items) / len(items)
            control = 100 * controls[stratum]
            unreachable = sum(1 for r in items if not r["reachable_b"])
            print(
                f"    {stratum:7s} n={len(items):4d}  hit {hit:5.1f}%  "
                f"control {control:5.1f}%  lift {hit - control:+5.1f}pp  "
                f"outside the DINOv2 crop: {unreachable}"
            )
        pooled = 100 * sum(r["hit"] for r in rows) / len(rows)
        print(f"    pooled  n={len(rows):4d}  hit {pooled:5.1f}%")


def _paired(a: dict, b: dict) -> tuple[list[int], list[int], list[dict]]:
    index_b = {(r["image_id"], r["category"]): r for r in b["items"]}
    hits_a, hits_b, rows = [], [], []
    for row in a["items"]:
        other = index_b.get((row["image_id"], row["category"]))
        if other is None or row["split"] != "reporting":
            continue
        hits_a.append(int(row["hit"]))
        hits_b.append(int(other["hit"]))
        rows.append({"a": row, "b": other})
    return hits_a, hits_b, rows


def compare() -> None:
    with open(os.path.join(RUNS, "dino-saliency-arma.json"), encoding="utf-8") as f:
        arm_a = json.load(f)
    with open(os.path.join(RUNS, "dino-saliency-armb.json"), encoding="utf-8") as f:
        arm_b = json.load(f)

    hits_a, hits_b, rows = _paired(arm_a, arm_b)
    n = len(hits_a)
    if n == 0:
        print("no paired objects; run both arms first")
        return

    a = np.array(hits_a, dtype=float)
    b = np.array(hits_b, dtype=float)
    diff = b - a

    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n, size=(RESAMPLES, n))
    means = diff[draws].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])

    print(f"\nreporting half, paired on {n} objects")
    print(f"  arm A  {100 * a.mean():5.1f}%   (CLIP unconditional, 7x7)")
    print(f"  arm B  {100 * b.mean():5.1f}%   (DINOv2 against the query image, 16x16)")
    print(
        f"  paired difference {100 * diff.mean():+5.1f} pp, 95% CI [{100 * low:+.1f}, "
        f"{100 * high:+.1f}] over {RESAMPLES} resamples"
    )

    per_stratum = {}
    for stratum in ("small", "medium", "large"):
        picked = [i for i, row in enumerate(rows) if row["a"]["stratum"] == stratum]
        if not picked:
            continue
        sa, sb = a[picked].mean(), b[picked].mean()
        per_stratum[stratum] = {
            "n": len(picked),
            "arm_a": round(100 * float(sa), 1),
            "arm_b": round(100 * float(sb), 1),
            "difference_pp": round(100 * float(sb - sa), 1),
        }
        print(
            f"  {stratum:7s} n={len(picked):4d}  A {100 * sa:5.1f}%  B {100 * sb:5.1f}%  "
            f"{100 * (sb - sa):+5.1f} pp"
        )

    beats_pooled = b.mean() > a.mean()
    never_worse = all(row["difference_pp"] >= 0 for row in per_stratum.values())
    excludes_zero = low > 0 or high < 0

    print("\nthe rule registered in DINO_SALIENCY_PROTOCOL.md:")
    print(
        f"  1. arm B beats arm A pooled, never lower per stratum : {beats_pooled and never_worse}"
    )
    print(f"  2. paired 95% CI excludes zero                       : {excludes_zero}")
    ships = beats_pooled and never_worse and excludes_zero
    print(f"  => arm B {'SHIPS' if ships else 'DOES NOT SHIP'}")

    verdict = {
        "n": n,
        "arm_a_pct": round(100 * float(a.mean()), 1),
        "arm_b_pct": round(100 * float(b.mean()), 1),
        "difference_pp": round(100 * float(diff.mean()), 1),
        "ci_pp": [round(100 * float(low), 1), round(100 * float(high), 1)],
        "resamples": RESAMPLES,
        "seed": SEED,
        "per_stratum": per_stratum,
        "beats_pooled_and_never_worse": bool(beats_pooled and never_worse),
        "ci_excludes_zero": bool(excludes_zero),
        "ships": bool(ships),
    }
    out = os.path.join(RUNS, "dino-saliency-verdict.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=1)
    print(f"wrote {out}")


def compare_bc() -> None:
    """The addendum rule: arm C must not lose the pointing game, and must be markedly
    more concentrated. The second condition exists because the first is blind to it."""
    with open(os.path.join(RUNS, "dino-saliency-armb.json"), encoding="utf-8") as f:
        arm_b = json.load(f)
    with open(os.path.join(RUNS, "dino-saliency-armc.json"), encoding="utf-8") as f:
        arm_c = json.load(f)

    hits_b, hits_c, rows = _paired(arm_b, arm_c)
    n = len(hits_b)
    b, c = np.array(hits_b, dtype=float), np.array(hits_c, dtype=float)
    diff = c - b

    rng = np.random.default_rng(SEED)
    means = diff[rng.integers(0, n, size=(RESAMPLES, n))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])

    conc_b = np.median([r["concentration"] for r in arm_b["items"]])
    conc_c = np.median([r["concentration"] for r in arm_c["items"]])

    print(f"\nreporting half, paired on {n} objects")
    print(f"  arm B  hit {100 * b.mean():5.1f}%   concentration median {conc_b:5.2f}x")
    print(f"  arm C  hit {100 * c.mean():5.1f}%   concentration median {conc_c:5.2f}x")
    print(
        f"  paired hit difference {100 * diff.mean():+5.1f} pp, "
        f"95% CI [{100 * low:+.1f}, {100 * high:+.1f}]"
    )
    print(f"  concentration ratio   {conc_c / max(conc_b, 1e-9):.2f}x")

    not_worse = (100 * diff.mean() >= -2.0) and (low > -2.0)
    sharper = conc_c >= 2.0 * conc_b

    print("\nthe rule registered in the DINO_SALIENCY_PROTOCOL addendum:")
    print(f"  1. does not lose the pointing game by more than 2 pp : {not_worse}")
    print(f"  2. at least 2x the concentration of arm B            : {sharper}")
    print(f"  => arm C {'SHIPS' if (not_worse and sharper) else 'DOES NOT SHIP'}")

    verdict = {
        "n": n,
        "arm_b_pct": round(100 * float(b.mean()), 1),
        "arm_c_pct": round(100 * float(c.mean()), 1),
        "difference_pp": round(100 * float(diff.mean()), 1),
        "ci_pp": [round(100 * float(low), 1), round(100 * float(high), 1)],
        "concentration_b": round(float(conc_b), 3),
        "concentration_c": round(float(conc_c), 3),
        "concentration_ratio": round(float(conc_c / max(conc_b, 1e-9)), 3),
        "does_not_lose_localisation": bool(not_worse),
        "at_least_twice_as_concentrated": bool(sharper),
        "ships": bool(not_worse and sharper),
    }
    out = os.path.join(RUNS, "dino-saliency-verdict-bc.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=1)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(ARMS))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--compare-bc", action="store_true")
    args = parser.parse_args()

    if args.arm:
        score_arm(args.arm)
    if args.compare:
        compare()
    if args.compare_bc:
        compare_bc()
    if not (args.arm or args.compare or args.compare_bc):
        parser.error("pass --arm a|b|c, --compare, or --compare-bc")


if __name__ == "__main__":
    main()
