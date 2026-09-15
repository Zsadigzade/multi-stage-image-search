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

---

# What happened

Run on 2026-09-07, `scripts/measure_speckle.py`, results in
`reports/metrics/runs/speckle.json`. Tuning split.

| min island | CLIP Dice | CLIP alone | DINOv2 Dice | DINOv2 alone | peaks moved |
|---|---|---|---|---|---|
| **1** (no removal) | 0.293 | 0.250 | 0.333 | 0.049 | 0 |
| 2 | 0.267 | 0.100 | 0.330 | **0.000** | 0 |
| 3 | 0.245 | 0.135 | 0.333 | **0.000** | 0 |
| 4 | 0.218 | 0.169 | 0.336 | **0.000** | 0 |

**No arm is adopted, and this time the gate is doing its job rather than being void.**
S3 holds everywhere -- zero peaks moved in 4800 map-arm combinations, as the
always-keep-the-peak's-island construction guarantees. The block is S2, and only on CLIP:
removing lone patches costs it **0.026** of Dice against a budget of 0.010, while it
costs DINOv2 **0.003** and removes **all** of its speckle.

## Why one number cannot serve both grids

A lone patch is 1/49 of a CLIP map and 1/256 of a DINOv2 map. In picture terms that is
**2.0 % of the crop against 0.4 %** -- a factor of five. On a 7×7 grid a single patch is
a legitimate small object; on a 16×16 grid it is below the size of anything the corpus
labels. The registration set an **absolute patch count across two grids whose patches
differ five-fold in area**, which is a units error of the same family as the ink-ratio
threshold set above its own ceiling earlier in this session.

CLIP's `alone` share rising again at K=3 and K=4 (0.100 → 0.135 → 0.169) is the same
coarseness showing through: with only four to seven patches painted on a 7×7 grid, the
peak is often alone, its island is kept by construction, and it becomes a larger share of
the little that survives.

## Not adopted, and not silently re-specified

`SPECKLE_MIN_PATCHES` ships at **1**, a no-op, so the mechanism, its tests and its
measurement are in the tree and nothing about the drawing has changed. Whether to
re-register the threshold as a **share of the grid** rather than a patch count -- which
would give 2 patches at 16×16 and no removal at 7×7, matching where the benefit and the
cost actually are -- is a decision for the operator, not one to take while holding the
table that says which way it comes out.

---

# Re-registration — the threshold in the right units

2026-09-07, operator's decision after reading the table above.

**Full disclosure: the patch-count table above was already visible when this was
written.** What changes here is the **unit** of the threshold and nothing else. The
gates, the arms' spacing, the population and the split are carried over unchanged, and
the units argument is prior to the numbers: a lone patch is 2.0 % of a 7×7 crop and
0.4 % of a 16×16 one, so an absolute count states two different things about two
pictures. That is true whatever the table says.

**Threshold:** the smallest island kept is `max(1, round(share x patches))`, so one
number means the same fraction of the picture on both grids.

**Arms:** `share in {0, 0.008, 0.012, 0.016}`. At 16×16 those are minimum islands of
1, 2, 3 and 4 patches; at 7×7 they are all 1, i.e. no removal, because a single patch
there is larger than the threshold. That asymmetry is the point, not a workaround.

**Rule:** adopt the **largest** share -- the most cleanup -- subject to, unchanged:

1. median Dice on the tuning split within **0.01** of no removal, on both families;
2. **zero** drawn peaks moved, checked on every map in both populations;
3. the evaluators rewrite their committed JSON with no change to any `hit`, `x` or `y`.

Dice is the budget rather than the objective on purpose. The defect is visual -- many
small islands read as a mosaic -- and Dice is nearly flat across these arms, so it cannot
choose between them; it can only say when cleanup has started costing coverage. The
picture is checked after the rule has spoken, and if it disagrees with the rule that is
reported rather than quietly acted on.

## What happened, in grid-share units

| share | patches at 7×7 | patches at 16×16 | CLIP Dice | DINOv2 Dice | DINOv2 alone | peaks moved |
|---|---|---|---|---|---|---|
| 0.000 | 1 | 1 | 0.293 | 0.333 | 0.049 | 0 |
| 0.008 | 1 | 2 | 0.293 | 0.330 | 0.000 | 0 |
| 0.012 | 1 | 3 | 0.293 | 0.333 | 0.000 | 0 |
| **0.016** | **1** | **4** | **0.293** | **0.336** | **0.000** | **0** |

**0.016 is adopted.** CLIP is untouched at every arm, which is the units fix working: a
single patch of a 7×7 grid is already larger than the threshold, so the removal happens
only where a lone patch is too small to be an object. DINOv2's Dice does not merely stay
inside the 0.01 budget, it **improves** by 0.003 — the islands being dropped were costing
precision (0.271 → 0.294) more than they were worth in coverage (0.452 → 0.422).

Zero peaks moved across all 4800 map-arm combinations.

**The picture agrees with the rule, with one thing left.** On `000000480842` the lattice
of discrete tiles in the sky is gone and both giraffes are still covered end to end. A
soft purple haze remains in the upper sky: that is a surviving island of four or more
patches, so it is not speckle by this definition — it is the map genuinely calling that
region somewhat similar to the query, and removing it would mean arguing with the map
rather than with the drawing. Reported, not acted on.

## Addendum, 2026-09-15 — the components were eight-connected

Everything above says **four-connected**, and neither the measurement nor the renderer
ever ran four-connected. Both called `cv2.connectedComponentsWithStats(field, 4)`; OpenCV's
second positional argument is the `labels` output array, not `connectivity`, so the 4 was
discarded and the default of **8** applied. `scripts/measure_speckle.py` computed S1 and
chose K under eight-connectivity, and `drop_speckle` has drawn under eight-connectivity
since it shipped, so the adopted rule and the served overlay agree with each other. What
is wrong is this document's word for the thing being measured.

Found while porting the renderer to the browser: the port followed the text and
disagreed with the backend's pixels on one real DINOv2 map, where two patches touching
only at a corner were kept by the backend as one island. Both calls now pass
`connectivity=8` explicitly, which changes no output. Whether a truly four-connected
measurement would pick the same K has not been run.

**Run the same day, and it does.** `python scripts/measure_speckle.py --connectivity 4`
(`runs/speckle-four-connected.json`) applies the rule unchanged with true
four-connectivity and adopts the same share, **0.016**: K = 4 on DINOv2's 16x16 grid,
tuning Dice 0.3287 against the eight-connected 0.3363, no drawn peak moved on either
family; on CLIP's 7x7 grid every arm is K = 1 and removes nothing. Four-connectivity
calls more patches alone (DINOv2 0.0909 against 0.0488 before removal) because diagonal
neighbours no longer count, and the rule still lands where it did. The shipped constant
stands under either reading of the registration; the default run still reproduces
`runs/speckle.json` byte for byte.
