"""
Render heatmap evidence into media/.

For each query the script runs a real search, takes the top result, and renders
that one image three ways: untouched, explained by the query that retrieved it,
and explained by an unrelated query. The third panel is the point — before the
attention fix every panel was identical, because the map was the image's own
luminance and never saw the text at all.

Two modes, same output:

    python scripts/generate_heatmap_examples.py
        In-process. Loads CLIP and opens data/chroma_db directly.

    python scripts/generate_heatmap_examples.py --api http://localhost:8000
        Over HTTP against a running deployment. Loads no model and opens no
        database, so it cannot collide with whoever owns the runtime, and it
        renders what the *deployed artifact* actually produces rather than what
        a local checkout would.
"""

import asyncio
import base64
import io
import json
import os
import sys
import urllib.parse
import urllib.request

from PIL import Image, ImageDraw

# The in-process mode needs the backend on the path; the API mode must not
# import it at all, so these imports are deferred into _run_in_process().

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
    from config import settings
    from models.attention_viz import generate_heatmap

    attention = engine.retrieval_encoder.get_query_conditional_attention(image, query)
    raw = generate_heatmap(image, attention, model_name=settings.CLIP_RETRIEVAL_MODEL)

    return _panel(Image.open(io.BytesIO(raw)), caption)


def _sheet(rows) -> int:
    """Stack the rendered rows and write media/heatmap_examples.png."""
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


# ---------------------------------------------------------------------------
# API mode — no model, no database
# ---------------------------------------------------------------------------


def _api_json(base: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Accept": "application/json"}
    if data:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def _api_bytes(base: str, path: str) -> bytes:
    with urllib.request.urlopen(base + path, timeout=120) as r:
        return r.read()


def _run_over_api(base: str) -> int:
    base = base.rstrip("/")
    os.makedirs(MEDIA_DIR, exist_ok=True)

    rows = []
    for query, contrast in PAIRS:
        response = _api_json(base, "/api/search/text", {"query": query, "top_k": 1})
        results = response.get("results") or []
        if not results:
            print(f"no results for {query!r}, skipping")
            continue

        top = results[0]
        image_id = top["image_id"]
        thumb = _api_bytes(base, top["thumbnail_url"])
        image = Image.open(io.BytesIO(thumb)).convert("RGB")
        print(f"{query!r} -> {top['filename']} (score {top['rerank_score']:.3f})")

        panels = []
        for text, caption in ((query, f'query: "{query}"'), (contrast, f'contrast: "{contrast}"')):
            hm = _api_json(
                base,
                f"/api/images/{urllib.parse.quote(image_id)}/heatmap"
                f"?query={urllib.parse.quote(text)}",
            )
            raw = base64.b64decode(hm["heatmap_base64"])
            panels.append(_panel(Image.open(io.BytesIO(raw)), caption))

        row = Image.new("RGB", (PANEL * 3, PANEL + LABEL_H), (18, 18, 20))
        row.paste(_panel(image, f"top result: {top['filename']}"), (0, 0))
        row.paste(panels[0], (PANEL, 0))
        row.paste(panels[1], (PANEL * 2, 0))
        rows.append(row)

    return _sheet(rows)


# ---------------------------------------------------------------------------
# In-process mode
# ---------------------------------------------------------------------------


async def main() -> int:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
    from search_engine import SearchEngine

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

    return _sheet(rows)


if __name__ == "__main__":
    if "--api" in sys.argv:
        raise SystemExit(_run_over_api(sys.argv[sys.argv.index("--api") + 1]))
    raise SystemExit(asyncio.run(main()))
