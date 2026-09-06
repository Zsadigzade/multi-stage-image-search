# Query resolution — measured, and not acted on

*2026-09-07. Protocol: [QUERY_RESOLUTION_PROTOCOL.md](QUERY_RESOLUTION_PROTOCOL.md),
registered before the run. Artifact: `runs/query-resolution.json`. Reproduce with
`python scripts/evaluate_query_resolution.py --n 500`.*

## The question

`images_dinov2_b14` was built by `scripts/index_dinov2.py` from the **256 px
thumbnails**. The CLIP `images` collection it copies its ids and metadata from was built
in Colab from val2017 **originals**, so every row of the DINOv2 collection carries
`filepath: /content/coco_val2017/<id>.jpg` while its vector was computed from a
thumbnail.

An upload is encoded from whatever the user sends, capped at 1600 px. DINOv2 resizes the
short side to 256 and crops 224, so a 640×480 photo is **downscaled** into that crop
while every indexed vector was **upscaled** into it from a thumbnail whose short side is
often about 192. Those are different image statistics.

**No benchmark in this repo could see it.** `evaluate_image_search.py` reads its query
vector out of the collection under test, so it never encodes a query image from a file.
That also means the published **+8.7 pp** DINOv2-over-CLIP result is *not* confounded by
this — each arm is internally consistent — and DINOv2 won it with the worse inputs.

## Result

500 queries, seed 42, same eligible set and head-category exclusions as the published
image-search run. Only the file the query vector is computed from differs. Both arms
search the same unmodified collection.

| query encoded from | P@10 | self rank-1 | self cosine |
|---|---|---|---|
| thumbnail — what the index was built from | 80.9 % | 100.0 % | **1.0000** |
| original — what an upload actually is | 80.8 % | 100.0 % | **0.9350** |

**original − thumbnail: −0.08 pp, 95 % CI [−0.96, +0.76].**

The rule fixed beforehand said the index is rebuilt from originals **only if that CI lies
entirely below 0**. It spans 0. **The thumbnails stay.**

## Reading it

**The mismatch is real and it is measurable in the right place.** Re-encoding a thumbnail
reproduces the stored vector exactly — self cosine 1.0000, and the arm reproduces the
published 80.9 % — while encoding the same photograph at full resolution lands at
**0.9350** against its own index entry. That is a 6.5 % gap between an image and itself.

**It costs nothing that P@10 can detect.** Self rank-1 is 100 % in both arms: even at
cosine 0.935 the correct image is still the nearest neighbour, because everything else in
the corpus is further away than that. The neighbourhood is stable under the distortion,
which is the property the product actually needs.

This is worth stating plainly because the number invites the opposite conclusion. A 6.5 %
drop in self-similarity looks alarming and buys nothing: **the ranking is what is being
sold, and the ranking does not move.** Had the rule not been written down first, 0.9350
would have been an easy excuse for a rebuild that a paired CI says would have changed
nothing.

## What was fixed anyway

The protocol made one thing unconditional: `index_dinov2.py` must stop writing metadata
that names a file its vectors were not computed from. A config value is a plan, a loaded
model is a fact, and a `filepath` is a claim about which pixels produced a vector.
