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
