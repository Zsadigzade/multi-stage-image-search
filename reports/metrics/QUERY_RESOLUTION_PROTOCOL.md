# Query resolution — protocol (pre-registered)

**Written 2026-09-07, before any of the numbers exist.** Committed on its own so the
decision rule can be shown to predate the result it judges. Same discipline as
[PART1_PROTOCOL.md](PART1_PROTOCOL.md) §6 and [DINO_SALIENCY_PROTOCOL.md](DINO_SALIENCY_PROTOCOL.md).

## 1. What prompted this

`scripts/index_dinov2.py` encodes from `settings.THUMBNAILS_DIR` — the 256 px
thumbnails. The CLIP `images` collection it copies its ids and metadata from was built
in Colab from val2017 **originals**; every row of `images_dinov2_b14` therefore carries
`filepath: /content/coco_val2017/<id>.jpg` while its vector was computed from a
thumbnail. The metadata describes a file the vector never saw.

PART1_PROTOCOL §6 already names this exact hazard, for the model it was written about:

> If the collection is built, the ViT-L/14 encoding must run over re-downloaded val2017
> **originals**. […] encoding L/14 from thumbnails while B/32 was encoded from originals
> would confound the experiment permanently and make a null result unreadable.

**The published DINOv2-vs-CLIP comparison is not confounded by this**, and that was
checked before writing this file: `evaluate_image_search.py` takes its query vectors out
of the collection under test, so each arm is thumbnails-against-thumbnails or
originals-against-originals, internally consistent. If anything the DINOv2 arm won
**+8.7 pp with the worse inputs**.

**The product is a different matter, and the benchmark cannot see it.** `POST
/api/search/image` and `/api/search/image_url` encode whatever the user supplies, capped
at `MAX_IMAGE_DIMENSION = 1600`. DINOv2 resizes the short side to 256 and crops 224, so
an uploaded 640×480 photo is **downscaled** into the crop while every vector in the index
was **upscaled** into it from a 256 px thumbnail whose short side is often ~192. Those are
different image statistics, and no benchmark here has ever encoded a query image from a
file rather than reading a stored vector.

## 2. Arms

Same 500-query image-search benchmark as `reports/metrics/dinov2-image-search.md`: same
`--seed 42`, same eligible set, same head-category exclusions, same P@10 definition.
Only the **source of the query vector** differs.

| Arm | Query vector encoded from |
|---|---|
| **T** | `data/thumbnails/<id>.jpg` — 256 px, what the index was built from |
| **O** | `data/val2017/<id>.jpg` — the original, what an upload actually is |

Both arms are re-encoded through `DinoEncoder.encode_image`, so neither reads a stored
vector, and both search the same unmodified `images_dinov2_b14`. The query image's own id
is excluded from its results, exactly as `search_similar` does.

## 3. Endpoints and decision rule, fixed before the numbers exist

- **Primary:** P@10, paired bootstrap CI on O − T, 10 000 resamples, seed 42.
- **Secondary, diagnostic only:** self-retrieval rank-1 rate — with the query image's own
  id *not* excluded, how often does the image find itself first? Arm T should be at or
  near 100 % because it re-computes the vector the index already holds; arm O's shortfall
  is the size of the mismatch in the most direct terms available.
- **The index is rebuilt from originals only if the CI on the primary lies entirely below
  0** — that is, only if encoding the query the way the product actually does measurably
  costs precision.
- If the CI spans 0, the mismatch is **recorded and not acted on**. The thumbnails stay,
  `index_dinov2.py` gains a comment saying the choice was measured, and no published
  number moves.
- If the CI lies entirely **above** 0, that is a surprise and gets written up as one; it
  does not license a rebuild either, because the rule above names one direction.
- Either way `scripts/index_dinov2.py` must stop writing metadata that names a file its
  vectors were not computed from. That is a correctness fix and is not conditional on any
  number.

**No iterating until a number moves.** One run, one seed, the rule above.

## 4. If a rebuild is warranted

The rebuilt collection is written under a **new name** and the existing one is left in
place, so the comparison stays reproducible and no published figure is silently
overwritten. `evaluate_image_search.py --space dinov2` is then re-run against each and
both results are reported, with the difference and its CI.
