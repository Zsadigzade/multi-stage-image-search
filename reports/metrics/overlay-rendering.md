# The overlay, measured

*2026-09-06. Four defects between a correct saliency map and the picture a reader
sees. None of them can move a localisation figure — every transform here is monotone
in the map and the pointing game scores the argmax — and all four were invisible to
the 287 tests that were green while they shipped.*

Artifacts: `runs/informative-threshold.json`, `runs/display-floor.json`,
`runs/overlay-visibility.json`. Reproduce with
`scripts/calibrate_informative.py`, `scripts/calibrate_display_floor.py`,
`scripts/measure_overlay_visibility.py`.

---

## 1. The gate scored the sharpest map a grid can hold at exactly chance

`is_informative` refuses a map that carries no information. Its statistic was the
top-3 share of the map's **positive** mass over the share a flat map of the same
**positive** count would give them:

    share / (3 / count_of_positive_patches)

With three or fewer positive patches that expression is 1.00 **by construction** —
identically the number a completely flat map gets — and the threshold is 1.5. So a
map with one blazing patch and 48 dead ones, the most concentrated map a 7×7 grid
can hold, was refused and the user was told *"no region of it pushed the similarity
score up"*, which was false: exactly one region had.

Gradient × activation clamps at zero, so sparse maps are not rare. Over 50 top
results across 10 queries, **2 were refused this way — including the top result for
`a dog`**, the first thing anyone clicks.

| map | old statistic | new statistic |
|---|---|---|
| 1 hot patch of 49 | 1.00 | 16.33 |
| 4 hot patches of 49 | 1.00 | 12.25 |
| flat 49 | 1.00 | 1.00 |
| measured DINOv2 profile, 256 | 4.34 | 15.03 |

The denominator is now the whole grid. **The rule for the constant was not
renegotiated**: it is still the smallest 0.5 step refusing ≥ 95 % of the family
independently measured at chance, and that family — CLIP's unconditional attention
rollout, 51.0 % against a 50.4 % control — is all-positive, so the change cannot
move it. Re-measured over 400 images:

| family | n | refused at 1.5 | median |
|---|---|---|---|
| CLIP unconditional (**chance**) | 400 | **97.2 %** | 1.26 |
| CLIP query-conditional (accept) | 400 | 0.2 % | 9.16 |
| DINOv2 against an unrelated query image (context) | 400 | 0.0 % | 6.08 |

**The threshold stays 1.5.**

## 2. The display floor described a map's shape, not how much of it was drawn

The overlay was scaled from `mean + 1.5 sigma`. Sigma is a statement about a map's
shape, and the two shipped families have very different shapes: CLIP's gradient ×
activation reaches about **5 sigma**, DINOv2's patch similarity often only **1.5**.
So one sigma rule left DINOv2 almost no dynamic range above its own floor.

Over the two 1200-map benchmark populations the localisation figures were scored
from, the sigma rule painted a mean **6.9 %** (CLIP) and **7.9 %** (DINOv2) of the
crop — but **1.7 % of DINOv2's maps painted under 2 %** of it while the gate had
already judged them to localise. The floor became the map's own 92.5th percentile:
**7.5 %**, the 0.5-point step nearest the pooled mean, so the ink was preserved and
the collapse was gone.

> **Superseded on 2026-09-07.** A percentile is a *rank*, so that floor kept a fixed
> number of patches whatever the map said — **20 of 256 on every DINOv2 map in the
> population, standard deviation 0.00000**, the same 20 for a giraffe filling the
> frame and a stop sign filling 2 % of it. It removed a 1.7 % tail failure by making
> a 100 % systematic one, and the metric it was judged on could not see the
> difference, because a constant and a distribution with the same mean score
> identically on a mean.
>
> The floor is now **`mean + 0.5 sigma`**, with the resulting share clamped into
> **[2 %, 50 %]** so the tail is still caught without freezing every other map.
> Chosen over four alternatives on Dice against the COCO boxes — a metric that scores
> all 49 or 256 patches rather than the one the pointing game scores. Held-out split:
> Dice **0.222 → 0.286** (CLIP) and **0.175 → 0.331** (DINOv2), object coverage
> **0.132 → 0.500** on DINOv2, and the painted share now correlates with the object's
> area at **+0.28** and **+0.21** where before it could not correlate at all.
> `runs/saliency-coverage.json`, registered in
> `saliency-coverage-preregistration.md`.

## 3. Opacity suppressed the low end twice, so a correct map drew nothing

Opacity follows the value — the fix for the earlier blue wash. But the colormap
*also* darkens towards its floor, so a patch just above the display floor is a near
black wash at 5 % alpha over the photograph: no visible mark at all.

Measured over 200 maps of each family: the share of the crop whose colour changes by
≥ 16/255, against the share the display floor calls salient. Four arms, the rule
registered first — *the simplest arm whose median visible share reaches the salient
share on **both** families*:

| arm | CLIP visible (salient 8.2 %) | DINOv2 visible (salient 7.8 %) |
|---|---|---|
| A full ramp, linear opacity *(shipping)* | 4.7 % | **3.2 %** |
| B ramp from index 96, linear | 5.1 % | 3.6 % |
| **C full ramp, sqrt opacity** | **9.6 %** ✓ | **7.9 %** ✓ |
| D ramp from 96, sqrt | 9.6 % ✓ | 7.5 % |

**Arm C.** One knob, not two, and it is the arm the rule selects. The eye preferred D
on three hand-picked pictures; the rule was written down first and D misses on
DINOv2, so D was not taken.

## 4. The colormap was a rainbow

JET's luminance rises to cyan and **falls again to red**, so a mid value can look
brighter than the peak, and every blob wears a blue-green ring that is a property of
the palette rather than of the model. Saliency is a magnitude and its colours have to
run in one direction. The overlay is INFERNO, whose luminance is monotone across the
whole ramp; a test pins that, and pins that JET would fail it.

No measurement decides this one and none is claimed: it is a rule about encoding a
magnitude, applied.

---

## What this did not change

Every transform above is monotone in the map, and the pointing game scores the
argmax patch, so **no localisation figure can move** —
17.5 / 59.0 / 80.5 for the text path and 25.0 / 49.0 / 81.5 for the image path stand
exactly as published. `evaluate_heatmap.py --arm 2`, `evaluate_dino_saliency.py
--arm b` and `evaluate_image_search.py --space dinov2` rewrite their committed
artifacts byte-for-byte after these changes.

## What is now visible and was not

With the image-path overlay actually drawn, DINOv2's map is **diffuse away from its
peak**: on `dog` queries the top 7.5 % of patches includes grass. Two candidate
explanations were checked and one is already dead — these are **not** the high-norm
register-token artifacts DINOv2 is known for: over four images the correlation
between saliency and pre-normalisation patch norm is −0.06 to +0.08, and the hot
patches and the norm outliers do not overlap at all. What remains is that patch
similarity against a *global* embedding is simply weak away from the peak, which is
what 49.0 % on medium objects already said. **The pointing game cannot see this** —
it scores one patch of 256 — so it is recorded here rather than claimed as fixed.
