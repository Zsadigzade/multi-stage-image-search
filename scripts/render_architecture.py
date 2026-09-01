"""Render reports/architecture.svg, the hand-drawn stack diagram.

reports/architecture.drawio is the editable source and is kept in step by hand.
This script exists so the published SVG is reproducible rather than a binary
somebody once exported: the jitter that gives the sketched look runs off a fixed
seed, so re-running produces the same bytes and a diff appears only when the
diagram itself changes.

    python scripts/render_architecture.py

Run from the repository root.
"""

import math
import os
import random

W, H = 1560, 1120
PAPER = "#fdfbf5"
INK = "#2f2b28"
MUTED = "#8a8178"

BLUE = "#3d6ea8"
AMBER = "#c07a2b"
GREEN = "#48865c"
PURPLE = "#6d5b93"
RED = "#b4553f"

FONT = "'Segoe Print','Bradley Hand','Comic Sans MS','Chalkboard SE',cursive"
MONO = "'Consolas','SF Mono',monospace"

rng = random.Random(20260901)
out: list[str] = []


def j(amount=1.7):
    return rng.uniform(-amount, amount)


def rough_line(x1, y1, x2, y2, colour=INK, width=1.6, passes=2, opacity=1.0):
    for p in range(passes):
        a = 0.9 if p == 0 else 1.5
        mx, my = (x1 + x2) / 2 + j(a * 2), (y1 + y2) / 2 + j(a * 2)
        out.append(
            f'<path d="M{x1 + j(a):.1f},{y1 + j(a):.1f} Q{mx:.1f},{my:.1f} '
            f'{x2 + j(a):.1f},{y2 + j(a):.1f}" fill="none" stroke="{colour}" '
            f'stroke-width="{width:.2f}" stroke-linecap="round" '
            f'opacity="{opacity * (1 if p == 0 else 0.55):.2f}"/>'
        )


def rough_rect(x, y, w, h, colour=INK, fill="none", width=1.7, r=10, fill_opacity=1.0):
    if fill != "none":
        out.append(
            f'<rect x="{x + j(1):.1f}" y="{y + j(1):.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{r}" fill="{fill}" fill-opacity="{fill_opacity}" stroke="none"/>'
        )
    rough_line(x + r, y, x + w - r, y, colour, width)
    rough_line(x + w, y + r, x + w, y + h - r, colour, width)
    rough_line(x + w - r, y + h, x + r, y + h, colour, width)
    rough_line(x, y + h - r, x, y + r, colour, width)
    for cx, cy, a0 in (
        (x + r, y + r, 180),
        (x + w - r, y + r, 270),
        (x + w - r, y + h - r, 0),
        (x + r, y + h - r, 90),
    ):
        pts = []
        for k in range(5):
            ang = math.radians(a0 + k * 22.5)
            pts.append(
                f"{cx + r * math.cos(ang) + j(0.7):.1f},{cy + r * math.sin(ang) + j(0.7):.1f}"
            )
        out.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{colour}" '
            f'stroke-width="{width:.2f}" stroke-linecap="round"/>'
        )


def text(x, y, s, size=15, colour=INK, anchor="start", weight="normal", font=FONT, opacity=1.0):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'fill="{colour}" text-anchor="{anchor}" font-weight="{weight}" '
        f'opacity="{opacity}">{s}</text>'
    )


def arrow(x1, y1, x2, y2, colour=INK, label=None, dashed=False, width=1.8, curve=0):
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    nx, ny = -(y2 - y1), (x2 - x1)
    n = math.hypot(nx, ny) or 1
    cx, cy = mx + nx / n * curve, my + ny / n * curve
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    out.append(
        f'<path d="M{x1 + j(0.8):.1f},{y1 + j(0.8):.1f} Q{cx:.1f},{cy:.1f} '
        f'{x2 + j(0.8):.1f},{y2 + j(0.8):.1f}" fill="none" stroke="{colour}" '
        f'stroke-width="{width}" stroke-linecap="round"{dash}/>'
    )
    ang = math.atan2(y2 - cy, x2 - cx)
    for d in (2.5, -2.5):
        a = ang + math.pi + d / 7
        out.append(
            f'<path d="M{x2:.1f},{y2:.1f} L{x2 + 12 * math.cos(a):.1f},'
            f'{y2 + 12 * math.sin(a):.1f}" stroke="{colour}" stroke-width="{width}" '
            f'stroke-linecap="round" fill="none"/>'
        )
    if label:
        text(
            cx + (10 if abs(x2 - x1) < 20 else 0),
            cy - 7,
            label,
            12,
            MUTED,
            "middle" if abs(x2 - x1) > 20 else "start",
        )


def chip(x, y, w, label, colour, sub=None):
    rough_rect(
        x, y, w, 30 if not sub else 42, colour, fill=colour, fill_opacity=0.07, width=1.3, r=7
    )
    text(x + w / 2, y + (20 if not sub else 18), label, 13, colour, "middle")
    if sub:
        text(x + w / 2, y + 33, sub, 10.5, MUTED, "middle", font=MONO)


def band(x, y, w, h, title, colour, note=None):
    rough_rect(x, y, w, h, colour, width=2.1, r=14)
    out.append(
        f'<rect x="{x + 18}" y="{y - 11}" width="{len(title) * 9.2 + 18}" height="22" '
        f'fill="{PAPER}" stroke="none"/>'
    )
    text(x + 27, y + 6, title, 16, colour, weight="bold")
    if note:
        out.append(
            f'<rect x="{x + w - 26 - len(note) * 7.0:.1f}" y="{y - 10}" '
            f'width="{len(note) * 7.0 + 20:.1f}" height="20" fill="{PAPER}" stroke="none"/>'
        )
        text(x + w - 16, y + 5, note, 11.5, MUTED, "end", font=MONO)


# ---------------------------------------------------------------------------

out.append(f'<rect width="{W}" height="{H}" fill="{PAPER}"/>')
text(46, 52, "Multi-Stage Image Search — architecture", 27, INK, weight="bold")
text(
    46,
    76,
    "text or image in, 5 000 MS-COCO photos ranked, and a saliency map for any one of them",
    14,
    MUTED,
)
text(W - 46, 52, "runs on one laptop, no GPU", 13, MUTED, "end", font=MONO)

LX, LW = 46, 940  # online lane
RX, RW = 1026, 488  # offline lane

# ---- browser --------------------------------------------------------------
band(LX, 116, LW, 104, "Browser", BLUE, "React 18 + Vite + Tailwind + TanStack Query")
for i, (lab, sub) in enumerate(
    [
        ("SearchBar", "text / upload / URL"),
        ("ResultsGrid", "ImageCard"),
        ("PreviewModal", "heatmap on demand"),
        ("PipelineStats", "per-stage ms"),
        ("QueryBreakdown", "per-term scores"),
    ]
):
    chip(LX + 22 + i * 182, 152, 168, lab, BLUE, sub)

# ---- transport ------------------------------------------------------------
arrow(LX + 210, 220, LX + 210, 268, MUTED, "dev: :5173", dashed=True)
arrow(LX + 730, 220, LX + 730, 268, MUTED, "prod: same origin :8000")
rough_rect(LX + 96, 268, 300, 40, MUTED, width=1.4, r=9)
text(LX + 246, 293, "Vite dev proxy   /api  /media  ->  :8000", 12.5, MUTED, "middle", font=MONO)
rough_rect(LX + 560, 268, 340, 40, MUTED, width=1.4, r=9)
text(LX + 730, 293, "FastAPI serves frontend/dist at  /", 12.5, MUTED, "middle", font=MONO)

# ---- api ------------------------------------------------------------------
band(LX, 344, LW, 150, "FastAPI  :8000", GREEN, "backend/app.py")
chip(LX + 22, 380, 150, "rate limiter", RED, "30 / min / IP")
for i, (lab, sub) in enumerate(
    [
        ("/api/search/text", "query, top_k, pool"),
        ("/api/search/image", "upload, never indexed"),
        ("/api/similar/{id}", "stored embedding"),
    ]
):
    chip(LX + 196 + i * 186, 380, 172, lab, GREEN, sub)
for i, (lab, sub) in enumerate(
    [
        ("/api/images/{id}/heatmap", "query-conditional"),
        ("/api/stats", "what is LOADED, not configured"),
        ("/media/thumbnails", "StaticFiles"),
    ]
):
    chip(LX + 22 + i * 306, 436, 292, lab, GREEN, sub)

arrow(LX + 470, 494, LX + 470, 556, INK)

# ---- engine ---------------------------------------------------------------
band(LX, 556, LW, 236, "SearchEngine — three stages", AMBER, "backend/search_engine.py")
stages = [
    (
        BLUE,
        "Stage 1  retrieval",
        [
            "CLIP ViT-B/32 encodes the text",
            "ChromaDB HNSW, cosine",
            "pool 50 by default, up to 200",
            "R@1 30.4 %  ·  R@10 65.9 %",
        ],
    ),
    (
        AMBER,
        "Stage 2  re-scoring",
        [
            "exact cosine over the candidates",
            "SAME ViT-B/32 space",
            "correctness pass, not a reranker",
            "0 reorders in 318 phrase queries",
        ],
    ),
    (
        GREEN,
        "Stage 3  explanation",
        [
            "gradient x activation, ViT @75 %",
            "7x7 grid mapped through the",
            "CENTRE CROP, not the whole image",
            "on demand, cached per render version",
        ],
    ),
]
for i, (col, title, lines) in enumerate(stages):
    x = LX + 22 + i * 302
    rough_rect(x, 594, 288, 176, col, fill=col, fill_opacity=0.06, r=11)
    text(x + 144, 620, title, 15, col, "middle", weight="bold")
    for k, ln in enumerate(lines):
        text(
            x + 144,
            646 + k * 21,
            ln,
            11.5,
            INK if k < 3 else MUTED,
            "middle",
            font=MONO if k == 3 else FONT,
        )
    if i < 2:
        arrow(x + 288, 682, x + 302, 682, INK, width=1.6)

# ---- data -----------------------------------------------------------------
band(LX, 840, LW, 122, "Data on disk", PURPLE, "data/  105 MB, gitignored, baked into the image")
for i, (lab, sub) in enumerate(
    [
        ("ChromaDB", "5 000 x 512-D, cosine"),
        ("thumbnails", "5 000 x 256 px"),
        ("heatmap cache", "keyed by RENDER_VERSION"),
        ("images", "empty by design"),
    ]
):
    chip(LX + 22 + i * 228, 878, 214, lab, PURPLE, sub)

arrow(LX + 160, 792, LX + 160, 840, PURPLE, width=1.6)
arrow(LX + 700, 792, LX + 700, 840, PURPLE, width=1.6)

# ---- offline lane ---------------------------------------------------------
band(RX, 116, RW, 380, "Offline — indexing", MUTED, "Colab T4, once")
steps = [
    ("MS-COCO val2017", "5 000 images + annotations"),
    ("01_colab_index_coco.ipynb", "CLIP image embeddings"),
    ("chroma_db_val.zip", "via Google Drive"),
    ("data/chroma_db", "extracted locally"),
]
for i, (lab, sub) in enumerate(steps):
    y = 156 + i * 84
    rough_rect(RX + 30, y, RW - 60, 54, MUTED, fill=MUTED, fill_opacity=0.05, r=10)
    text(RX + RW / 2, y + 24, lab, 14, INK, "middle")
    text(RX + RW / 2, y + 42, sub, 11, MUTED, "middle", font=MONO)
    if i < 3:
        arrow(RX + RW / 2, y + 54, RX + RW / 2, y + 84, MUTED, width=1.5)
arrow(RX + 20, 452, LX + LW + 8, 898, PURPLE, dashed=True, width=1.6, curve=-30)
text(LX + LW - 4, 984, "unzipped once, by hand", 11, PURPLE, "end", font=MONO)

band(RX, 556, RW, 260, "Offline — evaluation", RED, "measured outside the app")
evals = [
    ("evaluate_retrieval.py", "captions: R@k, MRR"),
    ("build_query_set.py", "318 phrase queries, stratified"),
    ("evaluate_heatmap.py", "pointing game, 1 200 objects"),
    ("diagnose_heatmap_category.py", "why one category misses"),
]
for i, (lab, sub) in enumerate(evals):
    y = 592 + i * 48
    text(RX + 30, y + 18, lab, 13, INK, font=MONO)
    text(RX + RW - 30, y + 18, sub, 11, MUTED, "end")
    rough_line(RX + 30, y + 28, RX + RW - 30, y + 28, MUTED, 0.9, passes=1, opacity=0.5)
text(RX + RW / 2, 782, "50 queries re-run through the real SearchEngine:", 11, RED, "middle")
text(RX + RW / 2, 800, "the benchmark is not the product", 11, RED, "middle")

band(RX, 840, RW, 122, "Deployment", INK, "Dockerfile, three stages")
for i, (lab, sub) in enumerate(
    [
        ("node:build", "npm run build -> dist"),
        ("python:deps", "venv + CLIP weights"),
        ("runtime", "uvicorn, index baked in"),
    ]
):
    chip(RX + 26 + i * 150, 878, 138, lab, INK, sub)

# ---- footer ---------------------------------------------------------------
rough_line(46, 1000, W - 46, 1000, MUTED, 1.1, passes=1, opacity=0.5)
notes = [
    "Uploads are queries, never corpus — an index that grows when someone searches invalidates every accuracy number measured from it.",
    "/api/stats reports the model that was LOADED and the saliency that actually runs. A config value is a plan; a loaded model is a fact.",
    "The heatmap grid describes CLIP's centre crop. Stretching it over the whole image displaced it by 92 px on a 640x426 photo.",
]
for i, n in enumerate(notes):
    text(46, 1030 + i * 24, "·  " + n, 12.5, MUTED)

svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
    f'height="{H}" font-family="{FONT}">\n' + "\n".join(out) + "\n</svg>\n"
)
OUT = os.path.join(os.path.dirname(__file__), "..", "reports", "architecture.svg")
with open(OUT, "w", encoding="utf-8") as handle:
    handle.write(svg)
print(f"wrote reports/architecture.svg  ({len(svg) // 1024} KB)")
