# DINOv2 as a second embedding space — protocol

**Written 2026-09-01, before any DINOv2 vector existed.** Registered in its own
commit for the same reason `ab4c677` registered the ViT-L/14 rerank rule: an
acceptance threshold chosen after seeing the number is not a threshold.

## What is being added, and what is not

DINOv2 is a vision-only model. It has no text encoder and no shared text-image
space, so it **cannot** replace CLIP here — text search, the phrase benchmark and
the query-conditional heatmap all depend on a text tower DINOv2 does not have.

It is added as a **second embedding space serving the image-query paths only**:
`POST /api/search/image`, `POST /api/search/image_url`, and
`GET /api/similar/{image_id}`. Text search is untouched, and every text number in
this directory stays valid because nothing on that path changes.

Model: **DINOv2 ViT-B/14, Apache-2.0** (`facebook/dinov2-base`). 86 M parameters,
768-D output, 16×16 patch grid at 224×224. Chosen over ViT-S/14 for feature
quality and over ViT-L/14 for size; chosen over DINOv3 because DINOv3 ships under
a Meta community licence and a gated download, neither of which belongs in a
submitted coursework repository.

## The claim to be tested

> DINOv2 ViT-B/14 retrieves better image-to-image neighbours than CLIP ViT-B/32.

## Acceptance rule — fixed in advance

The existing protocol is reused **unchanged**: `PART1_PROTOCOL.md` §10, as run in
[image-to-image.md](image-to-image.md). Same 500 query images, same seed 42, same
head-category exclusion, same self-exclusion, same K = 10, same pool = 50. Only
the embedding space differs. One variable.

DINOv2 replaces CLIP on the image-query paths **only if all three hold**:

1. **It beats CLIP's measured 72.2 % P@10** on that identical query set.
2. **The paired difference, per query image, has a 95 % bootstrap CI that excludes
   zero** over 10 000 resamples. A higher mean with an interval spanning zero is
   not a result.
3. **Its random-ranking control lands at the same 3.9 %** it did for CLIP. The
   control depends only on the ground truth and the query set, both unchanged, so
   a different control means the harness moved and the comparison is void.

If 1 and 2 hold, DINOv2 becomes the image-query encoder and CLIP stays on text.
**If any of them fails, DINOv2 does not ship on that path** and this document
records the negative result, exactly as `vitl14-rerank.md` and
[textbook Grad-CAM](heatmap-localisation.md) did.

**Not part of the rule, and must not be substituted for it:** how good the
neighbours look by eye, how much cleaner the DINOv2 patch maps are, latency, or
that the model is newer.

## The saliency, which is judged separately and not by this rule

DINOv2 also gives a patch grid, so an image-to-image result can be asked *which
regions made these two images alike*. That is a new feature, not a replacement:
**it cannot be conditioned on a text query**, because there is no text tower to
condition on. It will be labelled as what it is — patch-feature similarity
between two images — and never presented as an answer to "why did this match my
words". `/api/stats` will report the DINOv2 model that is loaded, or `null`, on
the same rule as the rerank model: a config value is a plan, a loaded model is a
fact.

Its localisation is **not** measured by the pointing game in
`HEATMAP_PROTOCOL.md`. That protocol queries by COCO category name, which is a
text query; there is no text here to point with. If the DINOv2 saliency is to be
scored at all it needs its own protocol, and it will get its own document.

## Cost, stated before it is paid

- A second ChromaDB collection, `images_dinov2_b14`, 5 000 × 768-D.
- A second Colab pass over the corpus, `notebooks/05_colab_index_dinov2.ipynb`.
- Roughly 330 MB of additional weights in the container.

The container already carries a 105 MB index and CLIP's 338 MB. Whether the
result still fits a free Hugging Face Space is an open question, and the Space
does not exist yet either way. **The size cost is not a reason to accept a weak
result, and a good result is not a reason to ignore the size.**

## Reproducing

```
python scripts/evaluate_image_search.py --n 500                    # CLIP arm, already run
python scripts/evaluate_image_search.py --n 500 --space dinov2     # DINOv2 arm
python scripts/evaluate_image_search.py --compare clip dinov2      # paired CI
```
