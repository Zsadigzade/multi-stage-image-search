"""Build the self-contained presentation deck.

Reads deck.src.html, replaces every {{IMAGE:<path>}} marker with a downscaled
JPEG as a data URI, and writes deck.html.

The deck is inlined rather than left pointing at ../../media/ because it gets
opened away from the repository -- from a browser tab on another machine, from a
PDF export, from a hosted copy -- and a relative path that resolves on this
laptop and nowhere else is a broken slide in the room. Downscaling is what keeps
that affordable: the screenshots are 2.7 MB of PNG and a slide never shows more
than ~1400 px of them.

    python reports/presentation/build_deck.py
"""

from __future__ import annotations

import base64
import io
import re
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MAX_WIDTH = 1400
JPEG_QUALITY = 82

MARKER = re.compile(r"\{\{IMAGE:([^}]+)\}\}")


def encode(rel_path: str) -> str:
    src = (REPO / rel_path.strip()).resolve()
    if not src.is_file():
        raise SystemExit(f"missing image: {src}")

    image = Image.open(src).convert("RGB")
    if image.width > MAX_WIDTH:
        height = round(image.height * MAX_WIDTH / image.width)
        image = image.resize((MAX_WIDTH, height), Image.LANCZOS)

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    payload = base64.b64encode(buf.getvalue()).decode("ascii")
    print(f"  {rel_path}: {src.stat().st_size // 1024} KB -> {len(payload) // 1024} KB base64")
    return f"data:image/jpeg;base64,{payload}"


def main() -> int:
    source = HERE / "deck.src.html"
    target = HERE / "deck.html"
    if not source.is_file():
        raise SystemExit(f"missing template: {source}")

    html = source.read_text(encoding="utf-8")
    print("embedding images:")
    html = MARKER.sub(lambda m: encode(m.group(1)), html)
    target.write_text(html, encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
