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
