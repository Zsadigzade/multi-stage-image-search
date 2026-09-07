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

---

# What happened

Run on 2026-09-07, `scripts/measure_saliency_coverage.py`, results in
`reports/metrics/runs/saliency-coverage.json`. Chosen on the tuning split, reported on
the reporting split, as registered.

## Tuning split — the choice

| arm | CLIP Dice | DINOv2 Dice | pooled | collapse | r(area) CLIP / DINOv2 |
|---|---|---|---|---|---|
| A former quantile | 0.205 | 0.174 | 0.190 | 0.000 | +0.053 / **undefined** |
| **B mean+0.5sd** | **0.293** | **0.333** | **0.313** | 0.000 | +0.325 / +0.256 |
| C mean+1.0sd | 0.250 | 0.275 | 0.263 | 0.000 | +0.269 / +0.221 |
| D mean+1.5sd | 0.200 | 0.162 | 0.181 | 0.000 | +0.243 / **-0.087** |
| E otsu | 0.238 | 0.371 | 0.305 | 0.000 | +0.279 / +0.216 |

**Arm B is adopted.** It has the highest pooled Dice among the arms that pass both
gates. D fails responsiveness on DINOv2 at -0.087. E is second at 0.305, and the gap to
B is 0.0085, outside the 0.005 tie band, so the tie-break to the simpler arm does not
apply. Every arm's collapse rate is 0.000: the clamp does the job the fixed rank was
adopted for, without the freezing.

The clamp is worth naming as the reason D fails and B does not. A bare sigma rule is
what `display-floor.json` rejected; the same rule with the share clamped into
[2 %, 50 %] is the arm that wins.

## Reporting split — the held-out numbers

| | Dice | object coverage | precision | painted share | share sd | r(area) |
|---|---|---|---|---|---|---|
| CLIP, former | 0.222 | 0.133 | 0.500 | 0.081 | 0.00403 | +0.062 |
| **CLIP, adopted** | **0.286** | **0.250** | 0.400 | 0.137 | 0.05841 | **+0.276** |
| DINOv2, former | 0.175 | 0.132 | 0.350 | 0.078 | **0.00000** | **undefined** |
| **DINOv2, adopted** | **0.331** | **0.500** | 0.265 | 0.286 | 0.05722 | **+0.213** |

The overlay now paints half of the object on the image path instead of an eighth, and
precision falls from 0.35 to 0.265 to buy it -- which is the trade Dice was chosen to
adjudicate, and it adjudicated it before the numbers were visible.

`share sd` going from 0.00000 to 0.057 is the whole point: the overlay had no way to
say that one picture is more of its object than another, and now it does.

## Gate 3 holds

`evaluate_heatmap.py` arms 1 and 2 and `evaluate_dino_saliency.py` arms a, b, c and the
verdict all rewrote their committed JSON with no change to any `hit`, `x` or `y`.
`display_scale` is monotone and the evaluators score the raw map's argmax, so this could
not have moved and did not.

## Two things this broke, reported rather than fixed

**The blockiness is much reduced but not gone**, as the registration predicted it would
be: 20 isolated patches became 63 to 103 contiguous ones on the giraffe renders, so the
painted region follows the animal instead of tiling it. Patch structure is still visible
at the edges. That is the separate arm set, still owed.

🔴 **`measure_overlay_visibility.py` no longer selects any opacity arm.** Its rule is
"the simplest arm whose median visible share reaches the salient share on both
families". Under the new floor, CLIP's sqrt arm reaches (12.3 % visible against 12.2 %
salient) and DINOv2's does not (**23.9 % against 28.9 %**). The sqrt ramp still ships,
and it now makes about **83 %** of the salient region visible rather than all of it,
against the 41 % the linear ramp would manage.

This is structural, not a regression in the ramp: opacity is zero exactly at the floor,
so the larger the salient set the more of it sits near the floor at near-zero opacity.
Fixing it means a ramp that lifts off the floor without washing the region below it,
which is a third change and gets its own registration. `runs/overlay-visibility.json`
is committed showing `"arm": null` rather than left describing a floor that no longer
exists.
