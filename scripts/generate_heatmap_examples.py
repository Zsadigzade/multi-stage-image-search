"""
Render heatmap evidence into media/.

For each query the script runs a real search, takes the top result, and renders
that one image three ways: untouched, explained by the query that retrieved it,
and explained by an unrelated query. The third panel is the point — before the
attention fix every panel was identical, because the map was the image's own
luminance and never saw the text at all.

    python scripts/generate_heatmap_examples.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from PIL import Image, ImageDraw

from config import settings
from models.attention_viz import generate_heatmap
from search_engine import SearchEngine

PAIRS = [
    ("a dog playing outside", "a plate of food on a table"),
    ("a red double decker bus", "a person skiing on snow"),
    ("a cat sleeping on a couch", "an airplane taking off"),
]

PANEL = 320
LABEL_H = 28
MEDIA_DIR = os.path.join(os.path.dirname(__file__), "..", "media")


def _panel(image: Image.Image, caption: str) -> Image.Image:
    body = image.convert("RGB").resize((PANEL, PANEL), Image.LANCZOS)
    canvas = Image.new("RGB", (PANEL, PANEL + LABEL_H), (18, 18, 20))
    canvas.paste(body, (0, LABEL_H))
    draw = ImageDraw.Draw(canvas)
    if len(caption) > 46:
        caption = caption[:43] + "..."
    draw.text((6, 8), caption, fill=(235, 235, 235))
    return canvas


def _heatmap_panel(engine, image, query, caption):
    attention = engine.retrieval_encoder.get_query_conditional_attention(image, query)
    raw = generate_heatmap(image, attention, model_name=settings.CLIP_RETRIEVAL_MODEL)
    import io

    return _panel(Image.open(io.BytesIO(raw)), caption)


async def main() -> int:
    os.makedirs(MEDIA_DIR, exist_ok=True)
    engine = SearchEngine()

    rows = []
    for query, contrast in PAIRS:
        response = await engine.search_text(query)
        if not response.results:
            print(f"no results for {query!r}, skipping")
            continue

        top = response.results[0]
        path = engine.get_image_path(top.image_id)
        if not path:
            print(f"no local file for {top.image_id}, skipping")
            continue

        image = Image.open(path).convert("RGB")
        print(f"{query!r} -> {top.filename} (score {top.rerank_score:.3f})")

        row = Image.new("RGB", (PANEL * 3, PANEL + LABEL_H), (18, 18, 20))
        row.paste(_panel(image, f"top result: {top.filename}"), (0, 0))
        row.paste(_heatmap_panel(engine, image, query, f'query: "{query}"'), (PANEL, 0))
        row.paste(
            _heatmap_panel(engine, image, contrast, f'contrast: "{contrast}"'),
            (PANEL * 2, 0),
        )
        rows.append(row)

    if not rows:
        print("nothing rendered")
        return 1

    sheet = Image.new("RGB", (PANEL * 3, sum(r.height for r in rows)), (18, 18, 20))
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height

    out = os.path.join(MEDIA_DIR, "heatmap_examples.png")
    sheet.save(out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
