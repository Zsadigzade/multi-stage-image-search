from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from models.attention_viz import patch_centre  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ANNOTATIONS_ZIP = os.path.join(ROOT, "data", "annotations_raw", "annotations_trainval2017.zip")
ANNOTATIONS_MEMBER = "annotations/instances_val2017.json"
THUMBS = os.path.join(ROOT, "data", "thumbnails")
RUNS = os.path.join(ROOT, "reports", "metrics", "runs")
SAMPLE_PATH = os.path.join(RUNS, "heatmap-sample.json")
CACHE_PATH = os.path.join(RUNS, "heatmap-saliency-cache.npz")

SEED = 42
PER_STRATUM = 400
GRID = 7

STRATA = {"small": (0.0, 0.05), "medium": (0.05, 0.20), "large": (0.20, 1.01)}


def _load_annotations() -> tuple[dict, dict, dict]:
    with zipfile.ZipFile(ANNOTATIONS_ZIP) as z:
        data = json.loads(z.read(ANNOTATIONS_MEMBER))
    sizes = {img["id"]: (img["width"], img["height"]) for img in data["images"]}
    names = {c["id"]: c["name"] for c in data["categories"]}
    boxes: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for ann in data["annotations"]:
        if ann.get("iscrowd"):
            continue
        boxes[ann["image_id"]][ann["category_id"]].append(ann["bbox"])
    return sizes, names, boxes


def _stratum_of(area_fraction: float) -> str | None:
    for name, (lo, hi) in STRATA.items():
        if lo <= area_fraction < hi:
            return name
    return None


def build_sample() -> None:
    sizes, names, boxes = _load_annotations()
    have_thumb = {os.path.splitext(f)[0] for f in os.listdir(THUMBS) if f.lower().endswith(".jpg")}

    pairs = []
    for image_id, per_category in boxes.items():
        key = f"{image_id:012d}"
        if key not in have_thumb:
            continue
        width, height = sizes[image_id]
        image_area = width * height
        for category_id, bboxes in per_category.items():
            covered = sum(b[2] * b[3] for b in bboxes)
            fraction = min(1.0, covered / image_area)
            stratum = _stratum_of(fraction)
            if stratum is None:
                continue
            pairs.append(
                {
                    "image_id": key,
                    "category": names[category_id],
                    "boxes": [[round(v, 2) for v in b] for b in bboxes],
                    "width": width,
                    "height": height,
                    "area_fraction": round(fraction, 5),
                    "stratum": stratum,
                }
            )

    rng = random.Random(SEED)
    drawn: list[dict] = []
    for stratum in STRATA:
        pool = [p for p in pairs if p["stratum"] == stratum]
        rng.shuffle(pool)
        chosen = pool[:PER_STRATUM]
        if len(chosen) < PER_STRATUM:
            print(f"WARNING: {stratum} has only {len(chosen)} pairs, wanted {PER_STRATUM}")
        for i, item in enumerate(chosen):
            item["split"] = "tuning" if i % 2 == 0 else "reporting"
        drawn.extend(chosen)

    os.makedirs(RUNS, exist_ok=True)
    controls = {}
    for stratum in STRATA:
        items = [d for d in drawn if d["stratum"] == stratum]
        controls[stratum] = round(float(np.mean([i["area_fraction"] for i in items])), 5)

    with open(SAMPLE_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": SEED,
                "per_stratum": PER_STRATUM,
                "grid": GRID,
                "strata": {k: list(v) for k, v in STRATA.items()},
                "random_patch_control": controls,
                "n": len(drawn),
                "items": drawn,
            },
            f,
            indent=1,
        )
    print(f"wrote {SAMPLE_PATH}: {len(drawn)} items")
    for stratum, control in controls.items():
        n = sum(1 for d in drawn if d["stratum"] == stratum)
        print(f"  {stratum:7s} n={n:4d}  random-patch control {control * 100:5.2f}%")


def load_sample() -> dict:
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        return json.load(f)


def _grad_cam_proper(encoder, image: Image.Image, query: str) -> np.ndarray:
    import clip

    blocks = encoder.model.visual.transformer.resblocks
    from models.clip_encoder import GRADCAM_DEPTH

    layer = max(0, min(len(blocks) - 1, int(len(blocks) * GRADCAM_DEPTH)))

    image_tensor = encoder.preprocess(image).unsqueeze(0).to(encoder.device)
    text_tokens = clip.tokenize([query], truncate=True).to(encoder.device)

    captured: dict[str, torch.Tensor] = {}

    def _hook(module, inputs, output):
        output.retain_grad()
        captured["tokens"] = output

    handle = blocks[layer].register_forward_hook(_hook)
    try:
        encoder.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            image_features = encoder.model.encode_image(image_tensor)
            text_features = encoder.model.encode_text(text_tokens)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            (image_features @ text_features.T).squeeze().backward()
    finally:
        handle.remove()
        encoder.model.zero_grad(set_to_none=True)

    tokens = captured["tokens"]
    activations = tokens[:, 0].detach()
    gradients = tokens.grad[:, 0].detach()

    weights = gradients[1:].mean(dim=0)
    cam = (activations[1:] * weights).sum(dim=-1)
    return cam.float().cpu().numpy().astype(float)


def _saliency_for(encoder, item: dict, variant: str) -> np.ndarray:
    path = os.path.join(THUMBS, f"{item['image_id']}.jpg")
    image = Image.open(path).convert("RGB")
    if variant == "gradcam":
        return _grad_cam_proper(encoder, image, item["category"])
    return encoder.get_query_conditional_attention(image, item["category"])


def compute_saliency(variant: str) -> None:
    from models.clip_encoder import CLIPEncoder

    sample = load_sample()
    cache = dict(np.load(CACHE_PATH)) if os.path.isfile(CACHE_PATH) else {}
    todo = [
        it for it in sample["items"] if f"{variant}|{it['image_id']}|{it['category']}" not in cache
    ]
    if not todo:
        print(f"{variant}: already cached")
        return

    encoder = CLIPEncoder(model_name="ViT-B/32", device="cpu")
    started = time.time()
    for n, item in enumerate(todo, 1):
        key = f"{variant}|{item['image_id']}|{item['category']}"
        cache[key] = _saliency_for(encoder, item, variant).astype(np.float32)
        if n % 100 == 0 or n == len(todo):
            rate = (time.time() - started) / n
            print(f"  {variant} {n}/{len(todo)}  {rate * 1000:.0f} ms/map", flush=True)
    np.savez_compressed(CACHE_PATH, **cache)
    print(f"cached {len(todo)} maps for {variant}")


def _argmax_point(cam: np.ndarray, item: dict, mapping: str) -> tuple[float, float]:
    grid = cam.reshape(GRID, GRID)
    row, col = np.unravel_index(int(np.argmax(grid)), grid.shape)

    with Image.open(os.path.join(THUMBS, f"{item['image_id']}.jpg")) as im:
        tw, th = im.size
    scale = item["width"] / tw

    if mapping == "stretch":
        x = (col + 0.5) / GRID * tw
        y = (row + 0.5) / GRID * th
    else:
        x, y = patch_centre(row, col, GRID, GRID, tw, th)
    return x * scale, y * scale


def _in_any_box(x: float, y: float, boxes: list) -> bool:
    return any(bx <= x < bx + bw and by <= y < by + bh for bx, by, bw, bh in boxes)


def _object_reachable(item: dict) -> bool:
    with Image.open(os.path.join(THUMBS, f"{item['image_id']}.jpg")) as im:
        tw, th = im.size
    from models.attention_viz import crop_box

    left, top, right, bottom = crop_box(tw, th)
    scale = item["width"] / tw
    left, top, right, bottom = (v * scale for v in (left, top, right, bottom))
    for bx, by, bw, bh in item["boxes"]:
        if bx < right and bx + bw > left and by < bottom and by + bh > top:
            return True
    return False


ARMS = {
    1: ("gradact", "stretch", "current: grad*act, grid stretched over the whole image"),
    2: ("gradact", "crop", "geometry fixed: same saliency, mapped through the crop"),
    3: ("gradcam", "crop", "geometry fixed + channel-weighted Grad-CAM"),
}


def _top3_mass(cam: np.ndarray) -> float:
    positive = cam[cam > 0]
    total = float(positive.sum())
    if total <= 0:
        return 0.0
    return round(float(np.sort(positive)[-3:].sum()) / total, 4)


def _score_item(item: dict, cam: np.ndarray, mapping: str) -> dict:
    x, y = _argmax_point(cam, item, mapping)
    return {
        "image_id": item["image_id"],
        "category": item["category"],
        "stratum": item["stratum"],
        "split": item["split"],
        "hit": bool(_in_any_box(x, y, item["boxes"])),
        "x": round(x, 1),
        "y": round(y, 1),
        "reachable": _object_reachable(item),
        "all_negative": bool(cam.max() <= 0),
        "top3_mass": _top3_mass(cam),
    }


def run_arm(arm: int) -> None:
    variant, mapping, description = ARMS[arm]
    compute_saliency(variant)

    sample = load_sample()
    cache = dict(np.load(CACHE_PATH))
    results = [
        _score_item(item, cache[f"{variant}|{item['image_id']}|{item['category']}"], mapping)
        for item in sample["items"]
    ]

    out = os.path.join(RUNS, f"heatmap-arm{arm}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arm": arm,
                "variant": variant,
                "mapping": mapping,
                "description": description,
                "items": results,
            },
            f,
            indent=1,
        )
    print(f"\narm {arm} -- {description}")
    _report(results, sample["random_patch_control"])
    print(f"wrote {out}")


def _report(results: list[dict], controls: dict) -> None:
    for split in ("tuning", "reporting"):
        rows = [r for r in results if r["split"] == split]
        print(f"  {split}:")
        for stratum in STRATA:
            items = [r for r in rows if r["stratum"] == stratum]
            if not items:
                continue
            hit = 100 * sum(r["hit"] for r in items) / len(items)
            control = 100 * controls[stratum]
            unreachable = sum(1 for r in items if not r["reachable"])
            print(
                f"    {stratum:7s} n={len(items):4d}  hit {hit:5.1f}%  "
                f"control {control:5.1f}%  lift {hit - control:+5.1f}pp  "
                f"object outside crop: {unreachable}"
            )


def _bootstrap_ci(diffs: list[int], resamples: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    arr = np.asarray(diffs, dtype=float)
    means = rng.choice(arr, size=(resamples, arr.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare() -> None:
    sample = load_sample()
    controls = sample["random_patch_control"]
    arms = {}
    for arm in ARMS:
        path = os.path.join(RUNS, f"heatmap-arm{arm}.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                arms[arm] = json.load(f)["items"]
    if 1 not in arms:
        print("arm 1 has not been run; nothing to compare against")
        return

    base = {(r["image_id"], r["category"]): r for r in arms[1]}
    print("Paired against arm 1, reporting half only, 10 000 resamples.\n")
    for arm, items in arms.items():
        if arm == 1:
            continue
        print(f"arm {arm} vs arm 1 -- {ARMS[arm][2]}")
        overall: list[int] = []
        passes = True
        for stratum in STRATA:
            rows = [r for r in items if r["stratum"] == stratum and r["split"] == "reporting"]
            diffs = [int(r["hit"]) - int(base[(r["image_id"], r["category"])]["hit"]) for r in rows]
            overall.extend(diffs)
            lo, hi = _bootstrap_ci(diffs)
            hit = 100 * sum(r["hit"] for r in rows) / len(rows)
            control = 100 * controls[stratum]
            beats_control = hit > control
            regressed = hi < 0
            if not beats_control or regressed:
                passes = False
            print(
                f"  {stratum:7s} hit {hit:5.1f}% vs control {control:5.1f}%  "
                f"paired delta {100 * float(np.mean(diffs)):+5.1f}pp "
                f"CI [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
                f"{'  BEATS CONTROL' if beats_control else '  FAILS CONTROL'}"
            )
        lo, hi = _bootstrap_ci(overall)
        excludes_zero = lo > 0 or hi < 0
        print(
            f"  overall  paired delta {100 * float(np.mean(overall)):+5.1f}pp "
            f"CI [{100 * lo:+5.1f}, {100 * hi:+5.1f}]  "
            f"{'excludes zero' if excludes_zero else 'SPANS ZERO'}"
        )
        verdict = (
            "SHIPS"
            if (passes and excludes_zero and float(np.mean(overall)) > 0)
            else "does not ship"
        )
        print(f"  -> {verdict} under the pre-registered rule\n")


SUMMARY_PATH = os.path.join(RUNS, "heatmap-localisation.json")


def write_summary(shipped_arm: int) -> None:
    sample = load_sample()
    with open(os.path.join(RUNS, f"heatmap-arm{shipped_arm}.json"), encoding="utf-8") as f:
        arm = json.load(f)

    strata = {}
    for stratum in STRATA:
        rows = [r for r in arm["items"] if r["stratum"] == stratum and r["split"] == "reporting"]
        strata[stratum] = {
            "n": len(rows),
            "hit_rate": round(sum(r["hit"] for r in rows) / len(rows), 4),
            "control": round(sample["random_patch_control"][stratum], 4),
        }

    payload = {
        "protocol": "reports/metrics/HEATMAP_PROTOCOL.md",
        "shipped_arm": shipped_arm,
        "method": arm["description"],
        "split": "reporting",
        "seed": SEED,
        "grid": GRID,
        "strata": strata,
        "note": (
            "Pointing game: the hottest patch, mapped back through the centre crop, "
            "falls inside a COCO ground-truth box of the queried category. The "
            "control is the chance of a random point doing the same, which is why "
            "the small stratum's 1.5% and the large stratum's 50.4% are not "
            "comparable to each other."
        ),
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {SUMMARY_PATH} from arm {shipped_arm}")
    for stratum, row in strata.items():
        print(
            f"  {stratum:7s} hit {row['hit_rate'] * 100:5.1f}%  "
            f"control {row['control'] * 100:5.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pointing game for the heatmap: does the map land on the queried object?"
    )
    parser.add_argument("--build-sample", action="store_true")
    parser.add_argument("--arm", type=int, choices=sorted(ARMS))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument(
        "--summary",
        type=int,
        choices=sorted(ARMS),
        help="write heatmap-localisation.json from the arm that won under the rule",
    )
    args = parser.parse_args()

    if args.build_sample:
        build_sample()
    if args.arm:
        run_arm(args.arm)
    if args.compare:
        compare()
    if args.summary:
        write_summary(args.summary)
    if not (args.build_sample or args.arm or args.compare or args.summary):
        parser.print_help()


if __name__ == "__main__":
    main()
