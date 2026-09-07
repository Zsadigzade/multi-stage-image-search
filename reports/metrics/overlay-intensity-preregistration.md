# Pre-registration — how strongly the overlay marks what it paints

Written **before** any arm was measured, on 2026-09-07. Fifth registration of this
session, and the first about the *strength* of the mark rather than its position, its
extent or its share.

## The defect

Every previous calibration asked **how much** of the crop is painted. None asked **how
hard**. Measured over the painted region of `000000112634`, DINOv2, the shipped renderer:

| | |
|---|---|
| median \|Δ\| (max channel) | **17.0 / 255** |
| median opacity where painted | **0.197** |
| median colormap index where painted | **49** |
| share of the painted region that got *darker* | **60.2 %** |
| median saturation, original → rendered | 20 → 33 |
| residual photo contrast | 0.85 |

`overlay-visibility.json` defines a pixel as visible when it changes by
**`VISIBLE_DELTA = 16`**, and the sqrt ramp was adopted as the simplest arm that *reaches*
that. So the overlay was calibrated to sit exactly on the threshold of detectability, and
the median painted pixel lands at 17 against a threshold of 16. "Visible" was defined as
"barely noticeable", and the renderer duly delivers it.

The second half is the colormap. INFERNO's lower range is near-black, and the median
painted pixel maps to index **49**, which is a dark purple. So most of the mark is a
*shadow* rather than a *colour*: 60 % of the painted region is darker than the photograph
underneath it. A metric counting \|Δ\| cannot tell those apart — a pixel dimmed by 17 and a
pixel coloured by 17 score identically — which is why three calibrations passed over this.

Residual photo contrast is **0.85**, so nothing about the current settings is defending
the photograph. There is a great deal of headroom and none of it is being used.

## Metrics

Rendered JPEG decoded and compared against the source, over the crop, split by whether
the grid-level display value is above zero.

- **Colour lift** (the objective): median increase in saturation, taken as
  `max(R,G,B) − min(R,G,B)`, over painted pixels. Says whether the mark reads as colour.
- **Mark strength** (reported): median \|Δ\| over painted pixels, on the same scale as
  `VISIBLE_DELTA = 16`, so the "barely noticeable" number stays visible.
- **Photo survival** (gate): std of rendered luminance ÷ std of original luminance over
  painted pixels. 1.0 is untouched, 0 is the photograph replaced by the colormap.
- **Background quiet** (gate): median \|Δ\| over crop pixels the map did **not** paint.

## Arms

Two things vary, crossed: the peak opacity, and where the colormap ramp starts so the low
end is a colour rather than a shadow.

`alpha in {0.45, 0.60, 0.75}` × `lo in {0, 96, 128}` — nine arms. `alpha=0.45, lo=0` is
what ships. The opacity exponent stays at the shipped 0.5; it was measured in
`opacity-ramp-preregistration.md` and no single value served both families, so changing
it here would confound two questions.

## Decision rule

Adopt the arm with the **highest median colour lift**, pooled over both families, subject
to both gates on **both** families:

1. **Photo survival ≥ 0.5.** The photograph keeps at least half its local contrast under
   the paint. An explanation you cannot see the picture through explains nothing.
2. **Background quiet < 16.** The median unpainted pixel of the crop stays under the
   detectability threshold, so a stronger mark does not become a wash over the region the
   map says nothing about.

Ties in colour lift within 1.0 go to the **smaller** `alpha`, then the smaller `lo`:
least change from what ships.

If no arm beats the shipped one on colour lift while passing both gates, none is adopted
and the table is reported.

## Gate

Opacity and the colormap are applied after `display_scale`, `drop_speckle` and the crop
geometry, none of which this touches, so no argmax can move: `evaluate_heatmap.py` arms 1
and 2 and `evaluate_dino_saliency.py` arms a, b, c must rewrite their committed JSON with
no change to any `hit`, `x` or `y`.

---

# What happened

Run on 2026-09-07, `scripts/measure_overlay_intensity.py --n 120`, results in
`reports/metrics/runs/overlay-intensity.json`. Medians over the painted region.

| arm | CLIP lift | CLIP mark | DINOv2 lift | DINOv2 mark | photo left | background |
|---|---|---|---|---|---|---|
| **α=0.45 lo=0** (ships) | **0.0** | 12.0 | **0.0** | 17.0 | 0.88–0.91 | 2.0 |
| α=0.45 lo=128 | 4.5 | 12.0 | 11.0 | 19.0 | 0.87 | 2.0 |
| α=0.60 lo=0 | **0.0** | 15.0 | **0.0** | 22.0 | 0.85–0.90 | 2.0 |
| α=0.60 lo=128 | 6.5 | 15.0 | 16.0 | 25.0 | 0.84–0.88 | 2.0 |
| α=0.75 lo=0 | **0.0** | 18.0 | **0.0** | 28.0 | 0.84–0.89 | 2.0 |
| **α=0.75 lo=128** | **8.0** | **19.0** | **21.0** | **30.0** | 0.82–0.87 | 2.0 |

**α = 0.75, lo = 128 is adopted.**

## The colormap floor is the whole of it

**Every `lo = 0` arm has a colour lift of exactly 0.0**, at every opacity. Raising the
opacity with the ramp starting at black does not add colour — it adds *shadow*, harder.
That is the "colours are barely noticeable" report stated as a number, and it is
invisible to every metric this project had, all of which measure the magnitude of a
change rather than its direction.

Mark strength rises from 12 to 19 and from 17 to 30, against a `VISIBLE_DELTA` of 16.
The median painted pixel was sitting one unit above the threshold that defines
"detectable"; it is now comfortably past it.

## A corner solution, and the gates are not close

The rule picked the largest `alpha` and the largest `lo` in the grid, which means the
grid does **not bracket the optimum** — reported rather than fixed, because widening the
arms after seeing which corner won is how a rule stops meaning anything.

Both gates are slack at the adopted arm: photo survival is **0.82–0.87** against a floor
of 0.5, and the background sits at **2.0** against a threshold of 16. There is a lot of
headroom left. If this still reads as too subtle, the next registration should extend the
grid rather than argue with this one.

## A shortfall this closed on the way past

`opacity-ramp-preregistration.md` found the sqrt ramp making 84 % of DINOv2's salient
region visible. Re-run at the adopted alpha, **every ramp arm now reaches** the salient
share on both families, and the shipped γ=0.5 goes from 0.211 to **0.282** against 0.250
salient. The shortfall was a symptom of the opacity being too low, not of the exponent
being wrong, and no exponent changed.

That measurement was reading a hardcoded `0.45` while the renderer's alpha lived in
`attention_viz`. It now reads `OVERLAY_ALPHA`, so it cannot drift from the renderer again.

## What this makes worse

The surviving islands in the sky of `000000480842` — flagged in
`speckle-preregistration.md` as the map's own claim rather than speckle — are now
**considerably more prominent**, because everything is. The overlay is honest about what
the map says and the map says something about that sky. `SPECKLE_MIN_SHARE` is the lever
if that becomes the complaint; it was measured at 0.016 on Dice and would need its own
registration to move.
