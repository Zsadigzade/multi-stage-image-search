# DINOv2 on the image-query paths

Run 2026-09-01. Protocol: [DINOV2_PROTOCOL.md](DINOV2_PROTOCOL.md), registered in
`2bb7485` **before any DINOv2 vector existed**. Output:
`runs/image-to-image-clip.json`, `runs/image-to-image-dinov2.json`.

## Result

Same 500 query images, seed 42, same head-category exclusion, same self-exclusion,
K = 10, pool = 50. Only the embedding space differs.

```
paired over 500 query images, 10000 bootstrap resamples

clip        P@10   72.2%   control   3.9%
dinov2      P@10   80.9%   control   3.9%

dinov2 - clip: +8.7 pp  95% CI [+6.6, +10.8]

acceptance rule, reports/metrics/DINOV2_PROTOCOL.md
  1. beats the other arm            PASS
  2. paired CI excludes zero        PASS
  3. control unchanged              PASS

  verdict: SHIP
```

All three registered conditions hold, so DINOv2 ViT-B/14 is now the encoder for
`/api/search/image`, `/api/search/image_url` and `/api/similar/{image_id}`.

**The CLIP arm reproduced its published figure exactly** — 72.2 % and 3.9 %, the same
numbers in [image-to-image.md](image-to-image.md) from 2026-08-25. That is the evidence
the harness did not move underneath the comparison, and it is why condition 3 is worth
having: the control depends only on the ground truth and the query set, so an unchanged
control means the two arms differ in the one thing they were supposed to differ in.

## What did not change

**Text search is untouched.** DINOv2 has no text encoder. R@1 30.4 %, R@10 65.9 %,
MRR 0.4210, the phrase strata and every heatmap number are CLIP's and remain valid,
because nothing on that path was modified. `/api/stats` now reports `retrieval_model`
and `image_query_model` separately for exactly this reason.

## Why it wins, as far as this measurement can say

The score anchors were re-measured in the space that now answers image queries
(`runs/score-anchors.json`), and the two spaces are not comparable quantities:

| | CLIP ViT-B/32 | DINOv2 ViT-B/14 |
|---|---|---|
| top-1 of a stored image query, p50 | — | 0.6098 |
| top-1, p99 | 0.9491 | 0.9015 |
| **two random images, p50** | **0.4671** | **0.0129** |

Two unrelated COCO photos score **0.467** against each other in CLIP's image space and
**0.013** in DINOv2's. CLIP's image embeddings carry a large shared component — the usual
cone effect in a contrastively-trained joint space — so most of its cosine range is used
up before any similarity is expressed. DINOv2's are close to orthogonal when the images
are unrelated, leaving the whole range to say something.

This is an observation about the score distributions, not a proven mechanism. It is
consistent with the retrieval result and was not used to obtain it.

## What this does not license

- **It says nothing about text search.** Different task, different tower, unmeasured.
- **It says nothing about the heatmap.** DINOv2's patch grid is 16×16 against CLIP's
  7×7, and it is tempting to assume the saliency therefore improves. It has not been
  measured, the pointing game cannot measure it (that protocol queries by category
  *name*, and there is no text tower to point with), and no protocol for it exists yet.
- **The ground truth is still derived, not authored**, with all the limits recorded in
  [image-to-image.md](image-to-image.md): category overlap rewards cluttered scenes,
  head-category exclusion cuts both ways, and there is no hold-out — a user uploading
  their own photo is a path this does not test.
- **Nothing here was measured on a GPU or on a larger corpus.**

## Cost, as paid

Stated in advance in the protocol and confirmed:

- Second ChromaDB collection `images_dinov2_b14`, 5 000 × 768-D.
- ~330 MB of additional weights.
- The index took **33 minutes on this laptop's CPU** at 390 ms/image, batched 32.
  Colab was not needed at this corpus size, so `scripts/index_dinov2.py` replaced the
  notebook the protocol anticipated.

Whether the container still fits a free Hugging Face Space is **untested, and the Space
still does not exist.**

## Reproducing

```
python scripts/index_dinov2.py
python scripts/evaluate_image_search.py --n 500 --space clip
python scripts/evaluate_image_search.py --n 500 --space dinov2
python scripts/evaluate_image_search.py --compare clip dinov2
python scripts/measure_score_anchors.py
```

`--compare` applies the three registered conditions in code and prints the verdict, so
the rule is not re-interpreted by whoever reads the output.
