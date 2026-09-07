# Pre-registration — the opacity ramp under an adaptive floor

Written **before** any new arm was measured, on 2026-09-07, on branch
`heatmap-visibility`. Fourth registration of this session.

## The defect

`c19f885` replaced a fixed-rank display floor with an adaptive one, and re-running
`scripts/measure_overlay_visibility.py` under it now selects **no arm**:

| | salient share | A linear | B lo=96 linear | **C sqrt (ships)** | D lo=96 sqrt |
|---|---|---|---|---|---|
| CLIP 7×7 | 0.1224 | 0.0543 | 0.0621 | **0.1226** ✓ | 0.1262 |
| DINOv2 16×16 | 0.2891 | 0.0941 | 0.1038 | **0.2387** ✗ | 0.2267 |

Its rule is "the simplest arm whose median visible share reaches the salient share on
both families". The shipped sqrt ramp reaches it on CLIP and misses on DINOv2, making
about **83 %** of the salient region visible rather than all of it.

This is structural rather than a regression in the ramp. Opacity is
`0.45 x field^gamma` and `field` is zero exactly at the floor, so a patch just above the
floor is painted at almost no alpha. The larger the salient set, the more of it sits near
the floor — and the floor now keeps 29 % of a DINOv2 map where the rank kept 7.8 %. The
colormap suppresses the same end a second time, being near-black at its own floor, which
is the fault `overlay-visibility.json` was created for in the first place.

## Metric

Unchanged from `measure_overlay_visibility.py`: the median share of crop pixels whose
colour changes by **≥ 16/255**, against the median share the display floor calls salient.
Same 200-map populations, same `VISIBLE_DELTA`.

One correction to the instrument, made before reading any new arm: the salient share is
now taken **after** `drop_speckle`, because that is what the renderer draws since
`9149146`. Measuring the floor's output against a drawing that has had islands removed
would compare two different sets.

## Arms

Two things vary, crossed: where the colormap ramp starts (`lo`, so the low end is not
also near-black) and the exponent on the opacity (`gamma`, so the low end is not
suppressed twice).

`lo in {0, 96, 128}` x `gamma in {0.5, 0.33, 0.25}` — nine arms. `lo=0, gamma=0.5` is
what ships.

Opacity stays exactly zero where the field is zero in every arm, so nothing below the
floor is painted and the region's edge stays soft rather than becoming a hard step.

## Decision rule

Adopt the **simplest** arm whose median visible share **reaches** the salient share on
**both** families and exceeds it by no more than **25 %** on either. Reaching it is the
point; overshooting it means painting more than the map claims.

Simplicity is defined before the numbers: the smallest `lo` wins, and among equal `lo`
the `gamma` closest to the shipped 0.5 wins. Least change from what ships, not least
change from what scores best.

If no arm satisfies both bounds, none is adopted, the shortfall is reported with the
table, and the sqrt ramp stays.

## Gate

`display_scale`, `drop_speckle` and the crop geometry are untouched, and opacity is
applied after all of them, so no argmax can move: `evaluate_heatmap.py` arms 1 and 2 and
`evaluate_dino_saliency.py` arms a, b, c must rewrite their committed JSON with no change
to any `hit`, `x` or `y`.

---

# What happened

Run on 2026-09-07, `scripts/measure_overlay_visibility.py --n 200`, results in
`reports/metrics/runs/overlay-visibility.json`.

Correcting the instrument moved DINOv2's salient share from 0.289 to **0.250**: a fifth
of what the floor kept was speckle that `drop_speckle` had already been removing, so the
ramp was being asked to make visible a region the renderer does not draw.

| | salient | γ=0.5 (ships) | γ=0.33 | γ=0.25 |
|---|---|---|---|---|
| CLIP 7×7, lo=0 | 0.122 | **0.123** ✓ | 0.191 ✗ over | 0.238 ✗ over |
| CLIP 7×7, lo=96 | 0.122 | **0.126** ✓ | 0.175 ✗ | 0.223 ✗ |
| CLIP 7×7, lo=128 | 0.122 | **0.131** ✓ | 0.188 ✗ | 0.238 ✗ |
| DINOv2 16×16, lo=0 | 0.250 | 0.211 ✗ under | **0.283** ✓ | 0.318 ✗ over |
| DINOv2 16×16, lo=96 | 0.250 | 0.206 ✗ | **0.281** ✓ | 0.322 ✗ |
| DINOv2 16×16, lo=128 | 0.250 | 0.226 ✗ | **0.297** ✓ | 0.332 ✗ |

**Nothing is adopted.** Every arm lands inside the band on one family and outside it on
the other: CLIP wants γ=0.5 at every colormap floor, DINOv2 wants γ=0.33 at every
colormap floor, and no arm is inside both. The colormap floor barely matters — moving it
from 0 to 128 changes the visible share by under a point — so the exponent is the whole
question and one value cannot answer it.

## Why, and it is not new

The reason is already written in `attention_viz.py` and predates this session: **CLIP's
gradient × activation reaches about 5 σ and DINOv2's patch similarity often only 1.5**.
`display_scale` normalises each map onto [0, 1] against its own floor and peak, so
DINOv2's values pile up near 0 where CLIP's spread out. The same exponent therefore lands
in a different place on each family's distribution. That is a property of the two methods,
not of any number in this table.

The same shape of fault as the speckle threshold earlier today — one parameter asked to
serve two families that differ — and it has the same shape of answer: an exponent chosen
per family, or a mapping that is scale-free because it works on the value's **rank**
within the painted region rather than on the value.

## What ships

**Nothing changes.** `γ = 0.5, lo = 0` stays, and it makes about **84 %** of DINOv2's
salient region visible (0.211 against 0.250) and **101 %** of CLIP's. Both are far from
the failure this measurement was built for, where the overlay marked 3.2 % of the crop
for a map calling 7.8 % of it salient.

The shortfall is a refinement, and taking it would be the fourth parameter change to the
renderer in one session. It is written down here with its table so the next session can
start from the answer rather than the question.
