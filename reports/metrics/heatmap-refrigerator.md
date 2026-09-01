# Why `refrigerator` misses every time

**Date** 2026-09-01 · **Data** `runs/heatmap-arm2.json`, `runs/heatmap-sample.json`
**Reproduce** `python scripts/diagnose_heatmap_category.py --category refrigerator --stratum medium --render --against oven "kitchen cabinets" "fridge"`

## The observation

The pointing-game run reports hit rate by object size: 17.5 % small, 59.0 % medium,
80.5 % large. Those are pooled figures. Broken out by category, one entry does not
belong to its band:

| category | stratum | hits |
|---|---|---|
| **refrigerator** | medium | **0 / 10** |
| keyboard | medium | 1 / 6 |
| chair | medium | 4 / 23 |
| *medium band, all categories* | | *238 / 400 = 59.5 %* |

Ten misses out of ten, in the band where the average category finds its object more
often than not. That is not the size effect the report already explains.

## What it is not

Every one of the ten failing objects:

- is **reachable** — some part of the box falls inside the crop CLIP receives;
- is **not** `all_negative` — the map has positive weight somewhere;
- has **normal `top3_mass`**, 0.25 to 0.71 against a medium-band mean of 0.602.

So the map is not empty, not suppressed, and not pointing at an object the model was
never shown. It localises confidently and localises somewhere else.

**Cropping does not explain it either.** Share of box area inside the crop:

| | mean box inside crop |
|---|---|
| refrigerator, medium | **78.0 %** |
| medium band, all | 81.0 % |
| medium band, hits only | 85.4 % |
| medium band, misses only | 74.5 % |

Refrigerator sits between the band's hits and misses, and **six of the ten are 100 %
inside the crop and miss anyway**.

**There is no vertical bias in the renderer.** Over all 1 200 objects the hottest
patch lands at y/H **0.499** against a box centroid at 0.541, and the argmax row
histogram peaks at row 3 of 7 — the middle. Refrigerator alone lands at y/H **0.347**
against a box centroid of 0.561: about a fifth of the image height *above* the
appliance, six of ten times in rows 0–1.

## What it is

The maps fire on whatever large flat appliance or cabinet surface dominates the
kitchen. Three of the ten, rendered in `runs/refrigerator/`:

| image | ground truth | where the hottest patch lands |
|---|---|---|
| `000000453302` | fridge, left wall | the microwave on the counter |
| `000000135561` | fridge, lower centre | the tall upper cabinet above it |
| `000000384661` | fridge, sliver at right edge | the oven's control panel |

Measured directly: the saliency does not separate a refrigerator from the other
things in a kitchen. Mean correlation between the 49-patch maps for different
queries on these same ten images —

| pair | correlation |
|---|---|
| refrigerator vs *a photo of a* refrigerator | **+0.955** |
| refrigerator vs fridge | +0.888 |
| refrigerator vs **kitchen cabinets** | **+0.685** |
| refrigerator vs **oven** | **+0.655** |
| oven vs kitchen cabinets | +0.432 |

`refrigerator` is closer to both `oven` and `kitchen cabinets` than those two are to
each other. At a 7×7 grid one patch covers 32×32 pixels of the 224 crop, which is
enough to see *a large pale rectangular surface* and not enough to see which
appliance it is.

Rewording the query does not rescue it — `fridge` scores 2/10 and `oven` and
`kitchen cabinets` score 1/10 each, on ten images selected because they already
failed. **Those are diagnostic counts, not estimates.** Nothing here is a measurement
of anything, and none of it changes a reported number. The prompt template result is
consistent with the earlier finding in `prompt-template.md`: the templated map is
**+0.955** correlated with the bare one, so there was nothing for it to fix.

## How far it generalises

Weakly, and honestly: the effect is in the *large appliance* subset, not in kitchens
generally.

| stratum | all | large appliances | whole kitchen family | everything else |
|---|---|---|---|---|
| small | 17.2 % | **7.1 %** (1/14) | 8.9 % (9/101) | 20.1 % |
| medium | 59.5 % | **23.5 %** (4/17) | 54.4 % (37/68) | 60.5 % |
| large | 81.8 % | **100 %** (5/5) | 92.0 % (46/50) | 80.3 % |

Large appliances — refrigerator, oven, microwave, sink, toaster — run well below
their band at small and medium sizes and then hit 5/5 once they dominate the frame.
The wider kitchen family tracks its band, so this is about confusable appliances, not
about kitchens. **n is 14 and 17 in the two low cells.** That is far too small to
carry a claim on its own; it is consistent with the ten rendered cases, and it is
offered as consistency, not as evidence.

Only 6 of the 10 refrigerator images contain another *annotated* large appliance.
The other four still miss, which fits the rendered examples: two of the three shown
above fire on cabinetry, and cabinets are not a COCO category, so annotation
co-occurrence undercounts the competition.

## What follows

- **Nothing to fix in the renderer.** Geometry, crop handling, normalisation and
  suppression all behave correctly here. This is the resolution and the semantics of
  patch-level CLIP saliency, not a defect in this code.
- The honest statement for `heatmap-localisation.md` and the defence is that the map
  answers *"which region of this image made it match"*, and in a scene of similar
  surfaces that region is often the wrong instance of the right kind of thing.
- A finer patch grid is the only lever that could change it, and it would need
  measuring, not assuming. See the DINOv2 work for a 16×16 grid; whether it helps
  here is an open question and the acceptance rule goes in before the number.

## Related ceiling, previously unreported

`reports/metrics/heatmap-localisation.md` reports hit rates but not how many objects
could not be hit at all. From `runs/heatmap-arm2.json`:

| stratum | objects with no part inside the crop |
|---|---|
| small | **27 / 400 (6.75 %)** |
| medium | 4 / 400 |
| large | 0 / 400 |

So 6.75 % of the small stratum is unreachable by construction: the 17.5 % small hit
rate is measured against a ceiling of 93.25 %, not 100 %.
