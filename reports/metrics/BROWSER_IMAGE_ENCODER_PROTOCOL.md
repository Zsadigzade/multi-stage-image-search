# Browser image encoder — protocol

Registered 2026-09-15, before any browser image encoder was run against the index.

## Why

The static demo answers image queries and draws the image-query heatmap in the visitor's
browser, with an ONNX export of DINOv2 ViT-B/14 (`Xenova/dinov2-base`) run by
transformers.js 3.8.1. Unlike the text tower, the risk is not only the export: the
browser resizes and crops the picture with its own code, where the backend uses the
Hugging Face image processor. Every published image figure was measured with the backend.

"Find similar" needs no encoder at all — it ranks the stored vector of a corpus image —
so it ships independently of this rule, as exact cosine over the stored vectors.

## Arms

- **Baseline:** `backend/models/dino_encoder.py` `DinoEncoder` as the laptop loads it
  today, on the 256 px thumbnail: CLS token of `last_hidden_state`, L2-normalised; the
  map is `patch_similarity`.
- **Candidates**, smallest first: `onnx/model_quantized.onnx` (91 MB),
  `onnx/model_fp16.onnx` (173 MB), `onnx/model.onnx` (347 MB). In Chrome, wasm, the
  repository's own processor, the same thumbnail fetched from the site.

## Queries

200 corpus images drawn with seed 42 from the DINOv2 collection. Each ranks all 5 000
stored DINOv2 vectors by exact cosine with the query image itself excluded — what an
upload of that photo would see. The heatmap comparison uses the first 50 queries, each
drawn on its baseline top-1 result.

## Measures, per arm, against the baseline

1. **top-1 agreement** and **top-10 overlap** of the rankings.
2. **query embedding cosine**, minimum and median.
3. **map agreement**: Pearson correlation between the two 16x16 maps (median over the 50
   pairs) and the share of pairs whose hottest patch is the same.

Reported, not decided on: the baseline's own cosine to the stored vectors, which says
whether the backend's processor has drifted since indexing.

## Rule

- If `model.onnx` (fp32) has top-10 overlap **< 0.95**, the browser's preprocessing does
  not reproduce the backend's; no arm is adopted and neither upload search nor the image
  heatmap ships until that is explained.
- **Search** ships with the smallest arm reaching top-1 agreement **≥ 95 %** and top-10
  overlap **≥ 0.95**.
- **The image heatmap** ships with that same arm only if its median Pearson is
  **≥ 0.98** and its hottest patch agrees on **≥ 90 %** of pairs; otherwise search ships
  without it and the heatmap answers with its reason.

The bars sit below the text encoder's (0.97) because two independent resize
implementations cannot be expected to agree to the last pixel, and above the level at
which a visitor would see a different result list: 0.95 is at most one of ten changed.

## Addendum, 2026-09-15 — run 1 failed the first clause, and why

Run 1 (`runs/browser-image-encoder-run1-library-resize.json`) adopted nothing. fp32 and
fp16 were indistinguishable — top-1 88 %, top-10 overlap 0.936, median embedding cosine
0.992 — and the 8-bit export was unusable (overlap 0.086, cosine 0.12). By the rule's
first clause the browser's preprocessing did not reproduce the backend's, so nothing
shipped.

The explanation, found before any change: split by thumbnail, the 9 queries whose
shortest side is already 256 px — which need no resize — agree at median cosine 0.99985
and 100 % top-1; the 191 that are resized carry all of the disagreement. The backend's
processor is torchvision's uint8 bicubic resize with antialiasing and a truncating
centre crop (reproducing its pixel_values to 2e-7); transformers.js resizes with its
own code. PIL's bicubic is not a substitute: off by up to two grey levels on 56 of 60
thumbnails. A fixed-point emulation of torchvision's kernel matched with zero differing
values.

The one change for run 2: the browser feeds DINOv2 pixel values from
`frontend/src/lib/dinoPreprocess.js`, a port of that kernel held to the processor's
exact crop by checksum fixtures, and decodes images without EXIF rotation or colour
conversion, as `Image.open(...).convert("RGB")` does. Arms, queries, measures and bars
are unchanged.
