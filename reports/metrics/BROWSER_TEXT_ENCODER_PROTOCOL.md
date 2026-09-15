# Browser text encoder — protocol

Registered 2026-09-15, before any browser encoder was run against the index.

## Why

The permanent demo is a static site. It cannot run PyTorch, so text queries are
encoded in the visitor's browser by an ONNX export of the same CLIP ViT-B/32 text
tower (`Xenova/clip-vit-base-patch32`, run by transformers.js). Every published
text figure was measured with the OpenAI `clip` package in PyTorch. The static
site is only allowed to present those figures if its encoder ranks like the one
they were measured with.

## Arms

- **Baseline:** `clip.tokenize(truncate=True)` + `model.encode_text`, ViT-B/32,
  L2-normalised. What `backend/models/clip_encoder.py` does.
- **Candidates**, smallest first: `onnx/text_model_quantized.onnx` (64 MB),
  `onnx/text_model_fp16.onnx` (127 MB), `onnx/text_model.onnx` (254 MB).
  Tokenised with that repository's own `tokenizer.json`, padded to 77, the way
  transformers.js does it. Run with onnxruntime on CPU.

## Queries and ranking

All 318 queries of `eval/phrase_queries_v1.json`, plus 1 000 COCO captions (seed 42)
when `captions_val2017.json` is present. Each query ranks all 5 000 CLIP image
vectors of the `images` collection by exact cosine — the static site searches
exhaustively, so the comparison is exhaustive too.

## Measures

Per arm, against the baseline, over the phrase queries:

1. **top-1 agreement** — same image at rank 1.
2. **top-10 overlap** — mean |A ∩ B| / 10.
3. **embedding cosine** — minimum over queries.

The same three over the captions are reported, not decided on.

## Rule

- If `text_model.onnx` (fp32) has top-10 overlap **< 0.99**, the port is wrong
  (tokeniser or export), no arm is adopted, and the static site does not ship
  text search until that is explained.
- Otherwise adopt the **smallest** candidate with top-1 agreement **≥ 98 %** and
  top-10 overlap **≥ 0.97** on the phrase queries.

Near-ties are why the bar is not 100 %: the phrase benchmark has queries whose
top two scores differ in the fourth decimal, and fp16 moves the fourth decimal.
