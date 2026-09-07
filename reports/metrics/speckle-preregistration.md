# Pre-registration — the overlay's isolated patches

Written **before** any arm was measured, on 2026-09-07, on branch `heatmap-visibility`.
Third registration of this session; the first two are
`overlay-legibility-preregistration.md` and `saliency-coverage-preregistration.md`.

## The defect

Adopting an adaptive floor (`c19f885`) made the overlay cover the object, and made a
second fault visible that the old fixed rank had been hiding by painting almost nothing.

On `000000480842` — two giraffes in bush under a flat sky, DINOv2, 97 of 256 patches
painted — the display grid reads, row 4 of 16:

```
76   0  71   0   0   9   0   0   0   0   0  20  21   0   0  71
```

Hot, cold, hot, cold. The giraffes themselves are covered as one region, correctly. The
**sky** is a lattice of isolated single patches, and each one upsamples to a discrete
~25 px tile, so a featureless region renders as a mosaic of squares. That is the "it is
displayed as a square colour" half of the report.

The cause is not the floor's height. A flat region's patch tokens are nearly identical,
so their similarities to the query sit in a tight band; wherever that band happens to
straddle the map's own mean, half its patches cross the floor at random and half do not.
The population is mostly coherent — median 7 four-connected components with the largest
holding 70 % of the painted patches — so this is a tail of specks around a real region,
not a broken map.

## Metric

Per map, at grid resolution, over the same 1200-map populations and the same
tuning/reporting split as `saliency-coverage-preregistration.md`.

- **S1 — speckle share.** Fraction of painted patches lying in 4-connected components
  smaller than 2 patches, i.e. standing entirely alone. This is the thing being removed.
- **S2 — Dice against the COCO boxes**, exactly as defined in the coverage registration.
  Coverage was bought in `c19f885` and must not be given back to buy cleanliness.
- **S3 — the drawn peak does not move.** `argmax` of the displayed field must equal
  `argmax` of the raw map, for **every** map in both populations, checked exhaustively
  rather than sampled. The published localisation figures score the raw map's argmax; a
  renderer that moves the drawn peak would make the picture disagree with the number.

## Arms

One thing differs: `K`, the smallest 4-connected component of painted patches that is
kept. The component containing the map's argmax is **always** kept whatever its size, so
S3 cannot fail by construction and is checked anyway.

`K in {1 (shipped, no removal), 2, 3, 4}`.

## Decision rule

Adopt the **largest K** — the most cleanup — subject to all of:

1. **S2 within 0.01** of the shipped arm's median Dice on the tuning split, on both
   families. Cleanliness is not worth paying coverage for.
2. **S3 holds** on every map in both populations. Not negotiable.
3. **Localisation unmoved**: `evaluate_heatmap.py` arms 1 and 2 and
   `evaluate_dino_saliency.py` arms a, b, c rewrite their committed JSON with no change
   to any `hit`, `x` or `y`.

If no arm with `K > 1` satisfies all three, none is adopted and the mosaic is reported as
a defect with the table.

Reported alongside, not part of the rule: S1 before and after, and the painted share, so
that the cost in ink is visible.
