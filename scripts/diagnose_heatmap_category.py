"""Diagnose why one category misses in the pointing game.

The localisation run in scripts/evaluate_heatmap.py reports hit rates per size
stratum. When one category sits far below its stratum, that number says nothing
about why. This script answers the why for a single category:

  1. How much of each object's box is inside the crop the model receives, so a
     miss caused by cropping is separated from a miss on an object it saw.
  2. An overlay per object, with the crop, the ground-truth boxes and the hottest
     patch drawn on it, so the failure can be looked at rather than inferred.
  3. Whether the saliency separates the queried category from confusable ones,
     measured as the correlation between their maps on the same images.

Step 3 loads CLIP; steps 1 and 2 reuse the cached maps and need no model.

    python scripts/diagnose_heatmap_category.py --category refrigerator
    python scripts/diagnose_heatmap_category.py --category refrigerator \
        --stratum medium --against oven "kitchen cabinets" --render

The hit rates it prints for alternative queries are diagnostic. They come from a
handful of images chosen because they already failed, so they are not an estimate
of anything and must not be reported as one.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from models.attention_viz import crop_box, patch_centre  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
THUMBS = os.path.join(ROOT, "data", "thumbnails")
RUNS = os.path.join(ROOT, "reports", "metrics", "runs")
SAMPLE_PATH = os.path.join(RUNS, "heatmap-sample.json")
CACHE_PATH = os.path.join(RUNS, "heatmap-saliency-cache.npz")
GRID = 7


def load_items(category: str, stratum: str | None) -> list[dict]:
    sample = json.load(open(SAMPLE_PATH, encoding="utf-8"))
    items = [i for i in sample["items"] if i["category"] == category]
    if stratum:
        items = [i for i in items if i["stratum"] == stratum]
    if not items:
        raise SystemExit(f"no sampled objects for category={category!r} stratum={stratum!r}")
    return items


def thumb_size(image_id: str) -> tuple[int, int]:
    with Image.open(os.path.join(THUMBS, f"{image_id}.jpg")) as im:
        return im.size


def box_inside_crop(item: dict) -> float:
    """Share of the object's box area that lies inside the crop CLIP is given."""
    tw, th = thumb_size(item["image_id"])
    left, top, right, bottom = (v * item["width"] / tw for v in crop_box(tw, th))
    total = inside = 0.0
    for bx, by, bw, bh in item["boxes"]:
        total += bw * bh
        overlap_x = max(0.0, min(bx + bw, right) - max(bx, left))
        overlap_y = max(0.0, min(by + bh, bottom) - max(by, top))
        inside += overlap_x * overlap_y
    return inside / total if total else 0.0


def argmax_point(cam: np.ndarray, item: dict) -> tuple[float, float]:
    grid = cam.reshape(GRID, GRID)
    row, col = np.unravel_index(int(np.argmax(grid)), grid.shape)
    tw, th = thumb_size(item["image_id"])
    x, y = patch_centre(row, col, GRID, GRID, tw, th)
    scale = item["width"] / tw
    return x * scale, y * scale


def is_hit(item: dict, cam: np.ndarray) -> bool:
    x, y = argmax_point(cam, item)
    return any(bx <= x < bx + bw and by <= y < by + bh for bx, by, bw, bh in item["boxes"])


def patch_colour(value: float) -> tuple[int, int, int]:
    return int(255 * value), int(60 * (1 - abs(value - 0.5) * 2)), int(255 * (1 - value))


def render(item: dict, cam: np.ndarray, out_dir: str) -> str:
    """Original beside the overlay, with crop, boxes and hottest patch marked."""
    image = Image.open(os.path.join(THUMBS, f"{item['image_id']}.jpg")).convert("RGB")
    tw, th = image.size
    scale = tw / item["width"]
    left, top, right, bottom = crop_box(tw, th)

    grid = cam.reshape(GRID, GRID).clip(min=0)
    peak = grid.max() or 1.0
    cell_w, cell_h = (right - left) / GRID, (bottom - top) / GRID
    heat = Image.new("RGB", (tw, th))
    draw = ImageDraw.Draw(heat)
    for row in range(GRID):
        for col in range(GRID):
            draw.rectangle(
                [
                    left + col * cell_w,
                    top + row * cell_h,
                    left + (col + 1) * cell_w,
                    top + (row + 1) * cell_h,
                ],
                fill=patch_colour(float(grid[row, col] / peak)),
            )

    blended = Image.blend(image, heat, 0.5)
    draw = ImageDraw.Draw(blended)
    draw.rectangle([left, top, right, bottom], outline=(255, 255, 255), width=2)
    for bx, by, bw, bh in item["boxes"]:
        draw.rectangle(
            [bx * scale, by * scale, (bx + bw) * scale, (by + bh) * scale],
            outline=(0, 255, 0),
            width=3,
        )
    row, col = np.unravel_index(int(np.argmax(cam.reshape(GRID, GRID))), (GRID, GRID))
    px, py = patch_centre(row, col, GRID, GRID, tw, th)
    draw.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 255, 0), width=4)

    combo = Image.new("RGB", (tw * 2 + 8, th), (20, 20, 20))
    combo.paste(image, (0, 0))
    combo.paste(blended, (tw + 8, 0))
    path = os.path.join(out_dir, f"{item['image_id']}.png")
    combo.save(path)
    return path


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def compare_queries(items: list[dict], queries: list[str]) -> None:
    from models.clip_encoder import CLIPEncoder

    encoder = CLIPEncoder(model_name="ViT-B/32", device="cpu")
    maps: dict[tuple[str, str], np.ndarray] = {}
    for item in items:
        image = Image.open(os.path.join(THUMBS, f"{item['image_id']}.jpg")).convert("RGB")
        for query in queries:
            maps[item["image_id"], query] = encoder.get_query_conditional_attention(
                image, query
            ).astype(float)
        print(".", end="", flush=True)
    print()

    print(f"\nhit rate per query over these {len(items)} objects (diagnostic, not an estimate)")
    for query in queries:
        hits = sum(is_hit(i, maps[i["image_id"], query]) for i in items)
        print(f"  {query:30s} {hits}/{len(items)}")

    print("\nmean map correlation between query pairs")
    for a, b in itertools.combinations(queries, 2):
        mean = np.mean([cosine(maps[i["image_id"], a], maps[i["image_id"], b]) for i in items])
        print(f"  {a:30s} vs {b:24s} {mean:+.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose why one category misses in the heatmap pointing game."
    )
    parser.add_argument("--category", required=True)
    parser.add_argument("--stratum", choices=["small", "medium", "large"])
    parser.add_argument("--variant", default="gradact", choices=["gradact", "gradcam"])
    parser.add_argument("--render", action="store_true", help="write an overlay per object")
    parser.add_argument(
        "--against",
        nargs="*",
        default=[],
        help="extra queries to compare the saliency against; loads CLIP",
    )
    parser.add_argument("--out", default=None, help="directory for the overlays")
    args = parser.parse_args()

    items = load_items(args.category, args.stratum)
    cache = np.load(CACHE_PATH)

    print(f"{args.category} / {args.stratum or 'all strata'}: {len(items)} objects\n")
    print(f"{'image':16s} {'hit':5s} {'box inside crop':>16s}  argmax")
    inside = []
    for item in items:
        cam = cache[f"{args.variant}|{item['image_id']}|{item['category']}"]
        frac = box_inside_crop(item)
        inside.append(frac)
        x, y = argmax_point(cam, item)
        print(
            f"{item['image_id']:16s} {str(is_hit(item, cam)):5s} {frac * 100:15.1f}%  ({x:.0f},{y:.0f})"
        )
    print(f"\nmean box inside crop: {np.mean(inside) * 100:.1f}%")

    if args.render:
        out_dir = args.out or os.path.join(RUNS, args.category.replace(" ", "-"))
        os.makedirs(out_dir, exist_ok=True)
        for item in items:
            render(item, cache[f"{args.variant}|{item['image_id']}|{item['category']}"], out_dir)
        print(f"wrote {len(items)} overlays to {out_dir}")

    if args.against:
        compare_queries(items, [args.category, *args.against])


if __name__ == "__main__":
    main()
