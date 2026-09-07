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
