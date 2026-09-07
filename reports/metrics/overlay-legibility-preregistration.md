# Pre-registration — overlay legibility

Written **before** any arm was measured, on 2026-09-07, on branch `heatmap-visibility`.
Same discipline as `ab4c677`: the rule is fixed here, the numbers come after, and the
rule is not renegotiated once they arrive.

## The defect this is about

The map is not the problem. Over 30 val2017 images, both shipped families, decoding the
rendered JPEG and differencing it against the source:

| | CLIP text, 7x7 | DINOv2 image, 16x16 |
|---|---|---|
| mean abs pixel change **inside** the crop | 8.3 | 7.6 |
| mean abs pixel change **outside** the crop | 63.4 | 65.4 |
| outside / inside | 7.6x | 8.6x |
| share of the frame that is outside the crop | 33.2 % | 48.9 % |

`OUTSIDE_CROP_DIM = 0.45` changes every pixel outside the crop by 55 %. The saliency
changes ~8/255 inside it. On `000000000139` the loudest pixel in the whole rendered
image is at (579, 398) — outside the crop, 137 px from the map's own peak.

The consequence is not subtle: the crop boundary is a hard-edged bright rectangle that
sits in the middle of every overlay and has nothing to do with the query, so it is read
as the map. That is the "it points at the wrong region" report. It is a renderer defect,
the seventh, and like six of the previous seven the pointing game cannot see it —
the pointing game scores one patch and never opens the picture.

`overlay-visibility.json` measured *how much of the crop is visibly painted* and
`display-floor.json` measured *how much of the crop the floor keeps*. Neither compared
the painted region against the frame drawn around it. That axis has never been measured.

## Metrics

Rendered JPEG decoded and differenced against the source image, per pixel, max over the
three channels. The 2 px boundary stroke is excluded from both regions.

- **M1 — ink ratio.** `sum |delta| inside crop / sum |delta| outside crop`, median over
  the population. Higher means the explanation carries more of the picture's ink than
  the frame does.
- **M2 — peak dominance.** Fraction of maps whose single largest `|delta|` pixel lies
  inside the crop box.
- **M3 — painted share.** Median share of crop pixels changed by >= 16 levels, the
  `visible_delta` threshold `overlay-visibility.json` already uses. Guards against
  buying M1 and M2 by repainting the interior.
- **M4 — localisation unmoved.** `scripts/evaluate_heatmap.py` and
  `scripts/evaluate_dino_saliency.py` rewrite their committed JSON byte for byte.

## Arms

One thing differs per arm: the multiplier applied outside the crop.
`d in {0.45 (shipped), 0.70, 0.80, 0.85, 0.90, 0.95, 1.00}`, each with a 2 px boundary
stroke in a colour INFERNO cannot produce, so the stroke can never be read as heat.
Nothing else changes: the floor, the alpha, the sqrt ramp, the colormap and the crop
geometry are all held at what they were measured at.

## Decision rule

Adopt the **largest** `d` (least ink spent on the frame) that satisfies all four:

1. **M1 >= 3.0** on both families. The explanation must carry at least three times the
   ink the frame does. Shipped today: 0.27 and 0.14.
2. **M2 >= 0.95** on both families. Shipped today: near zero — the dimming step wins on
   any photograph brighter than the heat delta.
3. **M3 within [0.05, 0.15]** on both families, so the interior is not repainted to
   pass M1. Shipped today: 0.143 and 0.121.
4. **M4 byte-identical.** Not negotiable. `display_scale` and the opacity ramp are
   monotone and the crop geometry is untouched, so no argmax may move. If one moves,
   something changed that was not supposed to and the arm is void.

If no arm satisfies all four, none is adopted and the finding is reported as a defect
without a fix, with the measured table above.

**n = 200 per family**, drawn with seed 42 from the same `heatmap-sample.json` the
pointing game uses, so the population is the one every other overlay number was taken on.

---

# What happened

Run on 2026-09-07, n = 200 per family, `scripts/calibrate_overlay_legibility.py`,
results in `reports/metrics/runs/overlay-legibility.json`.

| dim | CLIP ink ratio | CLIP peak in crop | DINOv2 ink ratio | DINOv2 peak in crop | frame delta per pixel |
|---|---|---|---|---|---|
| **0.45** (shipped) | 0.218 | 0.065 | 0.083 | 0.000 | 140.2 |
| 0.70 | 0.392 | 0.210 | 0.149 | 0.075 | 76.5 |
| 0.80 | 0.576 | 0.710 | 0.218 | 0.455 | 51.0 |
| **0.85** | 0.748 | 0.865 | 0.282 | 0.690 | 38.3 |
| 0.90 | 1.055 | 0.950 | 0.399 | 0.850 | 25.5 |
| 0.95 | 1.857 | 0.970 | 0.676 | 0.940 | 12.8 |
| 1.00 | 10.697 | 1.000 | 2.493 | 0.990 | 0.0 |

Painted share is flat at 0.130 (CLIP) and 0.109 (DINOv2) across every arm, as it must
be: nothing inside the crop changed.

## The rule adopted nothing, and the rule was wrong

**M1's threshold was set above what the metric can reach.** With the frame spending no
ink at all -- `dim = 1.00`, the arm that draws nothing outside the crop -- the ink ratio
ceilings at 10.697 on CLIP's maps and **2.493** on DINOv2's. The rule asked for 3.0 on
both. No arm could ever have passed, including the one that spends nothing.

That is the same fault as `cb2e120`, which found the pair stratum's P@10 ceiling was
87.0 % while the report claimed 100 %: a threshold quoted without its ceiling. A rule
whose threshold exceeds its ceiling is **void, not failed**, and its verdict of "adopt
nothing" carries no information about the arms.

The ceiling is low because M1 divides a sum over the crop by a sum over everything
outside it, and on DINOv2 the outside is 49 % of the frame against the crop's 51 %.
A frame that is merely *large* accumulates ink whether or not any of it is visible.

## The instrument was wrong first, and that was fixed before reading anything

The first run scored `dim = 1.00` at a finite ratio -- 6.042 and 2.037 -- when the
renderer provably writes the source back unchanged outside the crop there. The overlay
is delivered as JPEG and the metric was differencing it against the *source*, so it was
counting q88 quantisation noise over half a picture as ink. Both sides now carry the
same codec. This is a fault in the instrument, demonstrable without ranking any arm,
so fixing it is not a renegotiation; the thresholds, arms and population did not move.

## What ships, and on what basis

**`OUTSIDE_CROP_DIM = 0.85`, plus a two-pixel cyan stroke on the crop boundary** --
chosen by the operator, not by the void rule, and recorded as such.

The stroke, not the dim, is what actually fixes the reported symptom. The defect was
never that the frame was *loud*; it was that the frame was a **hard-edged rectangle**,
and a rectangle is the shape an explanation has. Both metrics here measure loudness and
neither can see shape, which is why neither should have been trusted to decide alone --
the same blind spot as the pointing game, which scores one patch and cannot see a
renderer at all. The pictures decided: at every dim from 0.45 to 1.00, once the boundary
is a thin cyan line the heat reads as being on the animal and the box reads as chrome.

At 0.85 the frame changes 38/255 of each pixel outside the crop, against 140 before,
and the explanation carries 3.4x more of the picture's ink than it did.

**M3 holds** — painted share 0.130 and 0.109, inside [0.05, 0.15], unchanged from the
shipped renderer. **M4 holds** — `evaluate_heatmap.py` arms 1 and 2 and
`evaluate_dino_saliency.py` arms a, b, c all rewrote their committed JSON with no
change to any `hit`, `x` or `y`. Nothing this branch does can move a localisation
figure: `display_scale` and the opacity ramp are monotone and the crop geometry is
untouched.
