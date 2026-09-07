# Pre-registration — how much of the object the overlay covers

Written **before** any arm was measured, on 2026-09-07, on branch `heatmap-visibility`.
Same discipline as `ab4c677` and `69c86a0`: rule first, numbers after, no renegotiation.

## The defect

`display_scale` sets its floor with `np.quantile(values, 1 - DISPLAY_SHARE)`. A quantile
is a **rank**, so the floor keeps a fixed number of patches whatever the map says. Over
the 1200-map benchmark populations:

| | patches kept above the floor | painted share of the crop |
|---|---|---|
| CLIP gradient x activation, 7x7 | 4 of 49 (median = max = 4) | 0.0813, sd 0.0038 |
| DINOv2 patch similarity, 16x16 | **20 of 256, on every single map** | 0.0781, **sd 0.00000** |
| large objects, >= 20% of the image | | 0.0781 |
| small objects, < 5% of the image | | 0.0781 |

A giraffe filling 60 % of the frame is painted on 20 patches. A stop sign filling 2 % of
the frame is painted on 20 patches. The correlation between painted share and object area
is not weak, it is **undefined**: the painted share has no variance to correlate with.

The overlay is therefore structurally unable to cover an object, which is what "the heat
is barely noticeable and it is a square of colour, not covering the giraffe" is. The map
is not at fault — the peak has been on the object throughout.

`c946dda` used `mean + 1.5 sigma`, which is adaptive. `display-floor.json` replaced it
with a fixed share because the sigma rule left 1.7 % of DINOv2 maps painting under 2 % of
the crop. That traded a 1.7 % tail failure for a 100 % systematic one, and the metric it
was judged on -- mean painted share -- could not see the difference, because a constant
and a distribution with the same mean score identically on it.

## Metric

The pointing game scores one patch of 49 or 256 and is silent about the rest, which is
how six renderer defects reached production. This scores **all** of them.

Per item in `heatmap-sample.json` (which carries COCO boxes, an area fraction, a stratum
and a tuning/reporting split), at grid resolution:

- **painted** = patches with `display_scale(map) > 0`
- **object** = patches whose centre, mapped through `patch_centre` exactly as the pointing
  game maps it, falls inside any of the item's boxes
- **Dice** = `2 |painted AND object| / (|painted| + |object|)`

Dice is used rather than coverage alone because coverage is trivially maximised by
painting everything. Items whose boxes do not intersect the crop are excluded, using the
harness's own `_object_reachable`.

Reported alongside, not part of the rule: coverage, precision, painted share and its
standard deviation, and the correlation between painted share and object area.

## Arms

One thing differs: how the floor is chosen. The ceiling, the sqrt opacity ramp, the
colormap, the crop geometry and the boundary stroke are all held.

- **A** — shipped: `quantile(values, 1 - 0.075)`
- **B** — `mean + 0.5 sigma`
- **C** — `mean + 1.0 sigma`
- **D** — `mean + 1.5 sigma`, the rule `display-floor.json` replaced
- **E** — Otsu's threshold on the map's own values, parameter-free

B, C, D and E are clamped so the painted share lands in **[0.02, 0.50]**: below 0.02 is
the collapse `display-floor.json` exists to prevent, above 0.50 the overlay is a wash
rather than a mark. Arm A has no clamp because its share is already a constant.

## Decision rule

Chosen on the **tuning** split, reported on the **reporting** split, which is what that
split is in the sample for.

Adopt the arm with the **highest median Dice on the tuning split, pooled over both
families**, subject to all of:

1. **No collapse.** Share of maps painting under 2 % of the crop must be **<= 1.7 %** on
   both families -- the rate the sigma rule had, which is the fault `display-floor.json`
   was built to remove. An arm that reintroduces it is not adopted however it scores.
2. **Responsive.** Painted share must correlate with object area at **r >= 0.20** on both
   families. Shipped today: undefined, because the share is constant. An arm that paints
   a fixed amount is not an explanation of a particular picture.
3. **Localisation unmoved.** `display_scale` is monotone in its input, so no argmax can
   move: `evaluate_heatmap.py` arms 1 and 2 and `evaluate_dino_saliency.py` arms a, b and
   c must rewrite their committed JSON with no change to any `hit`, `x` or `y`.

If no arm satisfies 1–3, none is adopted and the defect is reported with the table.

Ties on median Dice within 0.005 go to the **simpler** arm, in the order E, D, C, B, A.

## Explicitly not in scope here

The painted tiles look square. That is a separate question -- the floor clips to hard
zero and a 16x16 grid is upsampled 25x -- and it gets its own arm set after this one, so
that each change is judged on one thing. It is expected to shrink on its own once a
region is painted instead of twenty isolated patches, and that expectation is written
here so it can be checked rather than assumed.
