# Heatmap localisation — result

Protocol: [`HEATMAP_PROTOCOL.md`](HEATMAP_PROTOCOL.md), committed 2026-09-01 before
the harness existed and before any number below did. Nothing in the rule was changed
after the fact.

Harness: `scripts/evaluate_heatmap.py`. Raw per-item results:
`runs/heatmap-sample.json`, `runs/heatmap-arm{1,2,3}.json`.

---

## Headline

**The heatmap was misregistered, not badly computed.** Fixing the coordinate mapping
raised the pointing-game hit rate by **7.8 pp overall, 95 % CI [+5.3, +10.5]**.
Replacing the saliency computation with textbook Grad-CAM on top of that changed
nothing measurable: **+0.8 pp, CI [−3.5, +5.2]**, an interval spanning zero.

So arm 2 ships and arm 3 does not. Under §6 of the protocol a fourth arm was
permitted only if no arm passed; arm 2 passed, so Chefer attention-rollout was not
built.

## The defect

CLIP preprocesses with `Resize(224)` on the short side and then `CenterCrop(224)`.
On a 640×426 image — the most common COCO val2017 shape — that resizes to 336×224
and keeps the middle 224 columns, so **33.4 % of the width never reaches the model**.
The 7×7 attention grid describes that crop.

`generate_heatmap` resized the grid to the full original image:

```python
heatmap_full = cv2.resize(heatmap_small, (orig_w, orig_h), ...)
```

| image | width the model saw | rightmost patch, true x | painted at x | error |
|---|---|---|---|---|
| 640×426 | 66.6 % | 503 | 594 | **92 px (14.3 % of width)** |
| 640×480 | 75.0 % | 526 | 594 | 69 px (10.7 %) |
| 500×500 | 100 % | 464 | 464 | 0 px |
| 428×640 | 100 % | 397 | 397 | 0 px |

**Zero error on square and portrait images, up to 92 px on landscape ones.** That is
why the symptom was "some images show unrelated results" rather than all of them, and
it is why nobody caught it by looking: over half the corpus rendered correctly.

The overlay also painted colour across the discarded bands, implying the model had
looked at pixels it was never given.

## Method

Pointing game. Query CLIP with the bare category name, take the argmax patch, map
its centre back through the resize and crop, and score a hit if it lands inside any
non-crowd COCO box of that category. 1200 (image, category) pairs, seed 42,
stratified by box area, each stratum split into a tuning half and a reporting half.
Every number below is from the reporting half, which no parameter was fitted on.

The control is the chance of a uniformly random point landing in the same box, which
is the box-area fraction. It is computed per stratum, and it has to be: **1.5 % for
small objects against 50.4 % for large ones**. A pooled hit rate over these strata
would track object size, not map quality.

## Results, reporting half, n = 200 per stratum

| stratum | control | arm 1 current | arm 2 geometry | arm 3 + Grad-CAM |
|---|---|---|---|---|
| small (<5 % area) | 1.5 % | 10.0 % | **17.5 %** | 16.0 % |
| medium (5–20 %) | 10.8 % | 48.5 % | **59.0 %** | 45.0 % |
| large (>20 %) | 50.4 % | 75.0 % | **80.5 %** | 75.0 % |

Paired against arm 1, per item, bootstrap CI over 10 000 resamples:

| | small | medium | large | overall |
|---|---|---|---|---|
| **arm 2** | +7.5 pp [+3.0, +12.5] | +10.5 pp [+6.0, +15.5] | +5.5 pp [+1.5, +9.5] | **+7.8 pp [+5.3, +10.5]** |
| **arm 3** | +6.0 pp [+1.0, +11.5] | −3.5 pp [−12.5, +5.5] | +0.0 pp [−8.5, +8.0] | +0.8 pp [−3.5, +5.2] |

Arm 2 satisfies all three conditions: it beats its control in every stratum, its
overall paired CI excludes zero, and no stratum regresses. Arm 3's overall interval
spans zero, so it fails condition (b) and does not ship.

## What this means

**The map does localise, and always did.** Even arm 1, with the geometry bug in
place, beat chance in every stratum — 48.5 % against 10.8 % on medium objects. The
feature was working and being drawn in the wrong place.

**Small objects stay hard, and that is a resolution limit rather than a fixable
bug.** One patch of a 7×7 grid covers 2.04 % of the image, and the median small
object covers less than that. 17.5 % against a 1.5 % control is a factor of eleven
over chance, which is a real signal, but it will not become a usable pointer without
a finer grid — ViT-B/16 would give 14×14. That is a different model and a different
index.

**Textbook-correct is not the same as better.** Channel-weighted Grad-CAM is the
published method and the one the code's own comments claimed to implement. Measured
against gradient×activation on the same 1200 items, it won nothing and lost 3.5 pp on
medium objects. The shipped method is therefore named for what it computes:
`/api/stats` reports `"method": "gradient x activation"`, not `"Grad-CAM"`. A caption
that names a method is a claim about what ran.

**Reporting a hit rate without its control would have inverted the ranking.** 17.5 %
on small objects reads as failure and is 11× chance; 80.5 % on large objects reads as
success and is 1.6× chance. The API serves both numbers together for that reason.

**Part of the small stratum cannot be hit at all.** CLIP centre-crops, so an object
lying entirely in a discarded band is never shown to the model and no map can point
at it. Counting those in the full 1200-item run:

| stratum | objects with no part inside the crop |
|---|---|
| small | **27 / 400 (6.75 %)** |
| medium | 4 / 400 |
| large | 0 / 400 |

So the small figure is measured against a ceiling of 93.25 %, not 100 %. The run has
recorded `reachable` per item since the harness was written; this is the first time
it has been reported. It does not change any number above — every arm faces the same
ceiling, and the paired comparisons are unaffected.

**One category misses far below its band, for a reason that is not size.**
`refrigerator` is 0/10 on medium objects where the band averages 59.5 %. It is not
cropping, not an empty map, and not the renderer. See
[heatmap-refrigerator.md](heatmap-refrigerator.md).

**Two more, found the same way.** `chair`/medium (4/23, p = 0.000) and `person`/large
(74/107, p = 0.001) both miss their band for reasons unrelated to refrigerator's — chair
because CLIP's representation is entangled with the person sitting in it, person/large for
three separate causes including one that is a grid-quantisation artefact on the metric, not
the map. A fourth attempt at fixing the map algorithmically (subtracting the
query-independent baseline saliency) was measured and lost. See
[heatmap-chair-person.md](heatmap-chair-person.md).

## Two other things fixed alongside

**A map with nothing positive is no longer rendered.** Min-max normalisation over
signed values painted the *least negative* patch red, so a query matching no part of
an image produced a confident, inverted overlay. `is_informative` now checks for any
positive weight and for whether the top three patches hold at least 20 % of the
positive mass; failing either, the API returns the plain image with
`localised: false` and a sentence saying so. The 20 % threshold was chosen on the
tuning half only.

**The discarded bands are dimmed rather than coloured**, so the picture still shows
what was searched for while making it visible that the model was given only the
middle square.

## Figures

`../../media/heatmap_examples.png` — regenerated after the fix.
`../../media/heatmap_examples_before.png` — the same three rows before it, kept so the
misregistration and its correction are both inspectable.

## Reproducing

```powershell
python scripts/evaluate_heatmap.py --build-sample
python scripts/evaluate_heatmap.py --arm 1     # ~11 min, CPU
python scripts/evaluate_heatmap.py --arm 2     # instant, reuses arm 1's saliency
python scripts/evaluate_heatmap.py --arm 3     # ~11 min
python scripts/evaluate_heatmap.py --compare
python scripts/evaluate_heatmap.py --summary 2
```

Arms 1 and 2 share their saliency and differ only in the coordinate mapping, which is
what isolates the cost of the geometry bug from everything else.
