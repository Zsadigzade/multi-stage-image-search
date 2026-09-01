# Heatmap localisation — measurement protocol (pre-registered)

Written 2026-09-01, **before the harness exists and before any of the numbers below
exist**. Committed on its own so the decision rule in §6 can be shown to predate the
results it judges, in the same way `ab4c677` pre-registered the ViT-L/14 rule. If a
later commit changes a rule in this file, that change is a finding in its own right and
must say what it was and why.

---

## 1. Why this is being measured at all

The heatmap is the only feature in this project whose output has never been scored. It
was accepted for months on the strength of looking plausible, and it was wrong the whole
time — twice, for two unrelated reasons, each of which degraded silently into a
convincing picture. The current check is that two different queries produce two
byte-different maps. That proves the map *responds* to the query. It does not prove the
map is *pointing at the right thing*, and nothing here has ever tested that.

A third defect was found on 2026-09-01 by arithmetic rather than by looking:

CLIP's preprocessing is `Resize(224)` on the short side followed by `CenterCrop(224)`.
For a 640×426 image — the most common COCO val2017 shape — that resizes to 336×224 and
keeps only the middle 224 columns, discarding **33.4 % of the width**. The 7×7 attention
grid therefore describes the centre crop. `attention_viz.generate_heatmap` then does
`cv2.resize(heatmap_small, (orig_w, orig_h))`, stretching that grid across the **whole
original image**.

| image | width the model saw | rightmost patch, true x | painted at x | error |
|---|---|---|---|---|
| 640×426 | 66.6 % | 503 | 594 | 92 px (14.3 % of width) |
| 640×480 | 75.0 % | 526 | 594 | 69 px (10.7 %) |
| 500×500 | 100 % | 464 | 464 | 0 px |
| 428×640 | 100 % | 397 | 397 | 0 px |

The overlay is misregistered on landscape images and correct on square and portrait
ones, and it paints colour over regions the model never received. This is a geometry
bug, independent of which saliency algorithm is used, and it is fixed regardless of what
this study concludes — it is established by the arithmetic above, not by the benchmark.

The open question this protocol answers is the one that remains after geometry is fixed:
**does the map localise the queried object better than chance, and does the saliency
algorithm matter?**

## 2. Environment, fixed for every run

| | |
|---|---|
| Machine | local, CPU only |
| Encoder | CLIP `ViT-B/32`, 12 blocks, 7×7 patch grid, Grad-CAM at `GRADCAM_DEPTH = 0.75` → block 9 |
| Images | `data/thumbnails/*.jpg`, aspect-preserved, longest side 256 px |
| Ground truth | `annotations/instances_val2017.json`, read from `data/annotations_raw/annotations_trainval2017.zip` |
| Seed | 42 |
| Cost | 327 ms per map, measured; 3 arms × 1200 images ≈ 20 min |

Thumbnails rather than originals because `data/images` is empty by design. Aspect ratio
is preserved to within 0.003, so ground-truth boxes map onto them by a single scale
factor and the geometry under test is unaffected.

## 3. The metric

**Pointing game.** For one (image, category) pair:

1. Query CLIP with the **bare category name** — `dog`, `stop sign`. Bare rather than
   templated because `PROMPT_TEMPLATE_MODE` was measured on this project and left off;
   using a template here would smuggle a rejected decision back in as an uncontrolled
   variable. It also makes the result directly comparable to the single-noun stratum of
   the phrase benchmark.
2. Take the argmax patch of the saliency map.
3. Map its centre back to original-image coordinates through the resize and crop.
4. **Hit** if that point falls inside any non-crowd ground-truth bounding box of the
   queried category.

Boxes rather than segmentation masks: the grid is 7×7, so one patch already covers
2.04 % of the image and mask-level precision would be measuring something the
representation cannot express.

A patch whose centre falls outside the crop cannot be produced by construction, but an
*object* entirely outside the crop can. Those pairs are counted as misses and reported
separately, because "the model was never shown the object" is a different failure from
"the model looked in the wrong place", and conflating them would flatter the fix.

## 4. Sample

Drawn once, seed 42, **before any arm is run**, and written to
`reports/metrics/runs/heatmap-sample.json` so every arm scores the identical set.

Stratified by ground-truth box area as a fraction of image area — the same
never-pool-the-strata rule the phrase benchmark already follows, and for the same
reason: a pooled mean over these strata tracks object size rather than map quality.

| stratum | box area | n |
|---|---|---|
| small | < 5 % | 400 |
| medium | 5–20 % | 400 |
| large | > 20 % | 400 |

Each stratum is split 50/50, seed 42, into a **tuning half** and a **reporting half**.
The weak-map threshold in §7 is chosen on the tuning half only. Every number reported
under §6 comes from the reporting half, which no parameter has seen. Without this split
a threshold fitted on the same images it is scored on would make the headline a fit
rather than a measurement.

## 5. Control

The random-patch baseline is the probability that a uniformly chosen point lands inside
a ground-truth box of the queried category — which is exactly the box-area fraction.
Over all 14 631 (image, category) pairs in val2017 the mean is **18.3 %** and the median
**6.5 %**. It is recomputed **per stratum on the drawn sample**, because the pooled
figure is dominated by `person` (median area 20.8 %) and `dining table` (35.8 %) and
would be the wrong control for the small stratum.

A derived ground truth needs a control quoted beside it, always. The hit rate alone is
uninterpretable.

## 6. Arms, and the rule that decides between them

**Arm 1 — current.** Unmodified, geometry bug included. Measured for the record so the
cost of the bug is a number rather than an assertion.

**Arm 2 — geometry fixed.** The 7×7 grid is painted only onto the sub-rectangle the
model actually received; the discarded bands are left uncoloured. Saliency computation
untouched. This isolates how much of the problem was registration.

**Arm 3 — geometry fixed + channel-weighted Grad-CAM.** As arm 2, but
`cam = grad * act` summed over channels is replaced by Grad-CAM proper: weight each
channel by its token-mean gradient, then sum. What ships today is gradient×activation,
which is a different and noisier method than the one the code and the reports call
Grad-CAM.

### The rule

An arm **ships** only if all three hold, evaluated on the reporting half:

- **(a)** its hit rate exceeds the random-patch control in every stratum;
- **(b)** the paired per-item difference against **arm 1** has a bootstrap 95 %
  confidence interval, 10 000 resamples, that **excludes zero**;
- **(c)** no stratum regresses against arm 1 with a CI clear of zero.

Paired and bootstrapped, never mean against mean: at these sample sizes an unpaired
comparison cannot separate a real few-point effect from noise, which is the rule already
established for prompt templating on this project.

If both arms 2 and 3 pass, **the higher overall hit rate ships**.

If **no arm passes**, the current saliency computation stays, and the reported finding is
that the heatmap does not localise better than chance at 7×7 — a real and defensible
result about the limits of CLIP explainability at this patch resolution, not a failure of
the study. Only in that case is a fourth arm built: Chefer-style attention-gradient
rollout, measured against this same sample and this same rule. Declared here so it cannot
be introduced post hoc.

**The geometry fix lands in every case**, including a null result, because §1 establishes
it by arithmetic and it does not depend on this measurement.

## 7. The weak-map threshold

A map with no positive signal is currently returned signed and then min-max normalised,
which renders the *least negative* patch red — an inverted map, shown with full
confidence, exactly when the query matches nothing in the image.

The replacement returns no overlay and says so. The criterion has two parts:

- **Fixed, not tuned:** `max(cam) <= 0`. No free parameter, so no leakage.
- **Tuned on the tuning half only:** a concentration threshold — the share of total
  positive mass held by the top 3 patches — below which the map is declared
  uninformative. The chosen value and the sweep behind it are reported.

Suppressed maps are excluded from the §6 hit rate and their count is reported alongside
it. An arm that improves its hit rate by declining to answer more often has not improved,
and the two numbers must be read together.

## 8. Artifacts

Every arm writes per-item results, not just a summary, so the pairing in §6(b) can be
recomputed by anyone:

```
reports/metrics/runs/heatmap-sample.json        the drawn sample, with strata and splits
reports/metrics/runs/heatmap-arm{1,2,3}.json    per-item hit/miss, argmax, suppressed flag
reports/metrics/heatmap-localisation.md         the write-up, controls quoted throughout
```

The harness is `scripts/evaluate_heatmap.py`, committed with the arm-1 baseline.
