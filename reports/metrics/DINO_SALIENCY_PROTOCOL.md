# DINOv2 saliency on the image-query path — protocol

**Written 2026-09-06, before any DINOv2 saliency map has been scored.** Registered
in its own commit for the same reason as `ab4c677` (ViT-L/14 rerank) and
`2bb7485` (DINOv2 retrieval): a threshold chosen after seeing the number is not a
threshold.

[DINOV2_PROTOCOL.md](DINOV2_PROTOCOL.md) promised this document. Its closing
section says the DINOv2 saliency "is **not** measured by the pointing game in
`HEATMAP_PROTOCOL.md` … If the DINOv2 saliency is to be scored at all it needs
its own protocol, and it will get its own document." This is that document.

## The defect being fixed

Since `fdcb13b`, an image query — upload, URL, or *find similar* — is ranked by
**DINOv2 ViT-B/14**. The explanation shown for those results is not.

`frontend/src/lib/search.js:70`, `heatmapQueryFor`, returns `null` for every
non-text mode. `backend/heatmap_service.py:90` then falls through to
`encoder.get_image_attention(image)`, and that encoder is **CLIP ViT-B/32**. So
the map drawn over an image-query result is:

- produced by a model that did not rank the image,
- **not conditioned on the query at all** — there is no text, and the query image
  is never passed in, so the same image yields the same map for every query,
- drawn on a 7×7 grid, one patch covering 32×32 px of the 224 px crop.

This is the failure `/api/stats` was built to prevent, in a place it does not
look: the interface presents an explanation under the name of a search it does
not explain.

DINOv2 exposes a 16×16 patch grid — 14×14 px per patch, **5.2× finer in area** —
and `DinoEncoder.explain_pair` already computes patch-to-query-embedding
similarity. It is written, tested (`tests/test_dino_encoder.py:75-97`) and unused.

## The claim to be tested

> For a result returned by an image query, a DINOv2 patch-similarity map against
> the query image localises the queried content better than the CLIP
> unconditional attention map that ships today.

## The two arms

Both arms score the **same 1 200 objects** already drawn in
`reports/metrics/runs/heatmap-sample.json` — same seed 42, same strata, same
tuning/reporting split. Nothing about the sample is redrawn.

| arm | saliency | grid | preprocessing | conditioned on |
|---|---|---|---|---|
| **A — ships today** | `CLIPEncoder.get_image_attention` | 7×7 | resize 224, crop 224 | nothing |
| **B — candidate** | `DinoEncoder.patch_similarity` | 16×16 | resize 256, crop 224 | the query image |

Arm A is *not* the 17.5 / 59.0 / 80.5 % figures in
[heatmap-localisation.md](heatmap-localisation.md). Those are the
**query-conditional** CLIP map on the *text* path, which is unchanged by this work
and is not in this comparison. Arm A is the weaker, unconditional map that is what
an image query actually gets today. Quoting the text figures against arm B would
compare two different products.

**One thing differs between the arms, and it is two things at once** — the model
and the conditioning — because that is the shipped alternative, not a laboratory
control. This protocol therefore cannot attribute a win to the model *or* to the
conditioning, and must not claim to. It answers only: is the thing users would
get better than the thing users get.

## How the query image is constructed

The pointing game asks whether the map lands on category *C*. Arm B needs a query
**image** standing for *C*, and it must be built without looking at any result.

For each COCO category, rank every val2017 image that has a thumbnail by the area
fraction *C* covers in it, descending. The **exemplar** for a target is the first
image in that ranking that is not the target itself, cropped to *C*'s largest
bounding box in it, expanded by a **10 % margin** on each side and clipped to the
image. That crop is encoded once per category with `DinoEncoder.encode_image` and
reused.

Deterministic, no seed, no tuning knob. Ties in area fraction break by image id
ascending.

**Stated gap, not discovered later:** the benchmark queries with a tight crop of
one object; the product queries with whatever photograph the user uploads, which
is usually a whole scene. This protocol measures object-level localisation and
does not measure scene-level localisation. A win here does not license a claim
about the second.

## Geometry

Arm B's grid describes **DINOv2's** crop, not CLIP's. DINOv2 resizes the short
side to **256** and centre-crops 224, so it discards a border on all four sides;
CLIP resizes the short side to 224 and crops only the long axis.

`crop_box(width, height, input_size=224, resize_short=256)` already takes the
resize separately from the crop — it was given that parameter on 2026-09-01
precisely so this could not rebuild the 92 px misregistration
(*a patch-grid overlay inherits the preprocessing geometry of the model it
explains* — the 92 px error that cost +7.8 pp to undo). `patch_centre` is called
with the same pair.

`generate_heatmap` currently hardcodes `crop_box(orig_w, orig_h)` at CLIP's
defaults. It is being changed to take the grid and the resize, and
`RENDER_VERSION` goes **2 → 3** with the drawing model added to the heatmap cache
key. A cache key made only of inputs outlives the code that filled it; this is the
second time that trap is being paid for in advance rather than after.

### Reachability is not equal between the arms

Because DINOv2 crops all four sides, **fewer objects are reachable under arm B
than under arm A**. An object entirely outside the crop cannot be pointed at by
any map, so this is a geometric handicap on the candidate, not a property of its
saliency. Both are computed and both are reported:

- `reachable_a` — intersects CLIP's crop box
- `reachable_b` — intersects DINOv2's crop box

## Control

Unchanged from the existing pointing game: the random-patch control is the mean
area fraction of the stratum, already committed in `heatmap-sample.json` —
**1.50 % small, 10.80 % medium, 50.38 % large**. It depends only on the ground
truth, which has not moved, so a different control means the harness moved and
the comparison is void.

**No hit rate in the write-up is quoted without its control.** 17.5 % is 11×
chance and 80.5 % is 1.6×; read apart, the ordering inverts.

## Acceptance rule — fixed in advance

Decided on the **reporting half only** (n = 600, `split == "reporting"`). The
tuning half is published alongside it and is not part of the decision.

Arm B replaces arm A on the image-query path **only if both hold**:

1. **Arm B's hit rate exceeds arm A's on the reporting half, pooled**, and is not
   lower than arm A in any individual stratum of that half.
2. **The paired per-object difference on the reporting half has a 95 % bootstrap
   CI excluding zero**, 10 000 resamples, seed 42, paired by
   `(image_id, category)`. A higher mean with an interval spanning zero is not a
   result.

All 1 200 objects are scored and both halves are published. Only the 600 in the
reporting half decide.

Every object is scored, including those whose map is all-negative or diffuse.
`all_negative` and `top3_mass` are recorded per item, as arms 1–3 already do, so
the `is_informative` threshold can be checked against DINOv2's distribution
afterwards — but that check is a diagnostic and **cannot be substituted into this
rule**.

**If the rule fails, arm B does not ship** and this document records the negative
result, as [vitl14-rerank.md](vitl14-rerank.md) and the Grad-CAM arm in
[heatmap-localisation.md](heatmap-localisation.md) did. In that case the CLIP
unconditional map stays, and the interface is corrected instead to say plainly
that it is not conditioned on the query — the honesty defect is fixed either way.

**Registered fallback, so it cannot be invented afterwards:** if the rule fails on
the raw comparison but arm B wins on the subset reachable under *both* crops, the
conclusion is *the DINOv2 crop is discarding the objects*, not *the map is
better*. That is a new hypothesis about preprocessing and requires its own
registration and its own run. It does not rescue this one.

**Not part of the rule, and must not be substituted for it:** how much sharper the
16×16 maps look, that DINOv2 is the model that ranked the image, that
`explain_pair` is already written, or that the current behaviour is indefensible.
The current behaviour being wrong is an argument for changing the *interface
copy*, which happens regardless. It is not evidence that this replacement is
better.

## Cost, stated before it is paid

- 1 200 DINOv2 forward passes plus ~80 exemplar encodes, CPU, one pass, cached to
  `reports/metrics/runs/dino-saliency-cache.npz`.
- 1 200 CLIP unconditional attention passes for arm A, same cache.
- A per-request query-embedding cache in the backend so the query image survives
  from search to heatmap click. Capped and in-memory; uploads still never enter
  the index.
- No reindex. No text-path change. **No number in
  `reports/SUPERVISOR_REPORT_STAGE2.md` is touched by this work.**

## Reproducing

```
python scripts/evaluate_dino_saliency.py --arm a       # CLIP unconditional, 7x7
python scripts/evaluate_dino_saliency.py --arm b       # DINOv2 exemplar, 16x16
python scripts/evaluate_dino_saliency.py --compare     # paired CI, the rule
```

Both arms write `reports/metrics/runs/dino-saliency-arm{a,b}.json`. As with
`evaluate_heatmap.py` and `evaluate_image_search.py`, a re-run must leave
`git diff` **empty**; that is what turns "did the refactor move a number?" into a
diff instead of an argument.

---

# Addendum, 2026-09-06 — arm C, and a metric the first run was blind to

**Written before arm C has been computed.** Same sample, same strata, same control.

## What went wrong with arm B, which shipped

Arm B won the pointing game by +27.5 pp and is visibly wrong. Its maps are a
rainbow wash over the whole photograph with a regular lattice of blobs, because
`patch_similarity` scores each patch of the *result* against the **CLS token** of
the query image — a single global summary. Every patch resembles a global summary
somewhat, so about half the patches come out positive and nearly uniform; the
renderer then clips negatives to zero and divides by the max, stretching that flat
positive half across the entire colour range.

Measured over 24 random image pairs: arm B's maps have a concentration of
**2.99×** a flat map, against **3.20×** for the CLIP text map — and the visible
defect is not that number, it is that half the image is warm.

**The pointing game could not see this.** It scores one patch, the hottest, and
asks whether it lands in a box. It says nothing about the other 255. A map whose
argmax is correct and whose remainder is noise scores identically to a clean one.
This is the same failure as a probe that cannot exceed the budget it tests: **the
metric had no way to return the answer that mattered.**

## Arm C

For each patch of the result, its similarity to the **best-matching patch of the
query image** — a dense correspondence in one space, rather than a comparison
against a summary vector in another.

```
scores[i] = max_j  cosine(result_patch[i], query_patch[j])
```

Cost: one extra forward pass of the query image, already computed during search.

## The rule, fixed before the run

Two conditions, and arm C must satisfy **both**. The second is the one that exists
because the first was blind.

1. **It must not lose the pointing game.** Paired against arm B on the reporting
   half, n = 600, 10 000 resamples, seed 42: arm C's hit rate must not be lower
   than arm B's by more than **2 pp**, and the CI of the difference must not
   exclude zero from below. Localisation is what was promised; a prettier map that
   points somewhere else is not an improvement.
2. **It must be markedly more concentrated.** Median concentration over the same
   1 200 maps must be **at least 2× arm B's**. Concentration is the top-3 positive
   mass divided by what a flat map of the same size would give — the same quantity
   `is_informative` now thresholds on.

If 1 fails, arm C does not ship and arm B stays with its known appearance problem
recorded. If 2 fails, the diagnosis above was wrong and gets written up as wrong.

**Not part of the rule:** that the maps look better by eye. That is what prompted
the work; it is not evidence, which is the whole reason this addendum exists
before the numbers do.

## Reproducing

```
python scripts/evaluate_dino_saliency.py --arm c
python scripts/evaluate_dino_saliency.py --compare-bc
```
