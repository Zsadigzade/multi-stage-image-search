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
