# DINOv2 saliency on the image-query path — result

Run 2026-09-06 under [DINO_SALIENCY_PROTOCOL.md](DINO_SALIENCY_PROTOCOL.md),
registered in `00b0de6` before either arm was computed. **Arm B ships.**

## What was being compared

Not "is the DINOv2 map good". The question was narrower and is the only one the
arms can answer: **is the map an image query gets now better than the best the
shipped code could have produced on that path.**

| arm | what it is | grid | conditioned on |
|---|---|---|---|
| A | the shipped fallback: `CLIPEncoder.get_image_attention` | 7×7 | **nothing** |
| B | `DinoEncoder.patch_similarity` against the query image | 16×16 | the query image |

Same 1 200 objects from `heatmap-sample.json`, same strata, same seed 42, same
random-patch control. The decision was made on the reporting half, n = 600.

## The result

Reporting half, hit rate of the hottest patch landing inside a ground-truth box:

| stratum | n | arm A | arm B | control | A vs control | B vs control |
|---|---|---|---|---|---|---|
| small (<5 % area) | 200 | 5.5 % | **25.0 %** | 1.5 % | 3.7× | 16.7× |
| medium (5–20 %) | 200 | 16.5 % | **49.0 %** | 10.8 % | 1.5× | 4.5× |
| large (>20 %) | 200 | 51.0 % | **81.5 %** | 50.4 % | **1.01×** | 1.6× |
| pooled | 600 | 24.3 % | **51.8 %** | — | | |

**Paired difference +27.5 pp, 95 % CI [+23.2, +31.8]** over 10 000 resamples,
paired per object. Both conditions of the registered rule hold: arm B beats arm A
pooled and is higher in every individual stratum.

Tuning half, published and not part of the decision: A pooled 23.2 %, B pooled
52.7 %.

## The finding that matters more than the win

**Read the arm A row for large objects: 51.0 % against a 50.4 % control.**

Stated exactly: an image query got *no map at all*. `heatmapQueryFor` returned
`null` for every non-text mode, `canFetchHeatmap` was false, and the modal printed
"Heatmap not available for image queries" without calling the endpoint. Arm A is
therefore not what users saw — it is **the best the shipped code could have
produced on that path had it been asked**, which is CLIP's unconditional
attention. Measuring it was the only way to know whether the missing feature was
worth adding or whether the fallback would have been fine.

It would not have been fine, twice over:

1. **It carries almost no information about the query.** 51.0 % against a 50.4 %
   control on large objects is a random patch. It is a property of the photograph;
   the same image yields the same map for every search.
2. **It would never have been drawn anyway** — see below.

Nothing failed while that was true. The `smoke_deploy` heatmap check byte-diffs
two queries against one image and passed throughout — for a *text* query. No test
covered what an image query received. Same shape as the misregistration bug: a
check that is necessary and never sufficient.

## A second defect the run exposed: the informativeness bar was absolute

`is_informative` refused to draw an overlay unless the three hottest patches held
**20 % of the positive mass**. That number was calibrated, implicitly, on one
saliency method at one grid size, and the run makes it measurable:

| map | patches | median top-3 mass | passes the 20 % bar |
|---|---|---|---|
| CLIP query-conditional (text path) | 49 | 0.545 | 99.3 % |
| CLIP unconditional (arm A) | 49 | 0.076 | **0.0 %** |
| DINOv2 patch similarity (arm B) | 256 | 0.077 | **0.2 %** |

Three patches out of 256 cannot reach the share three out of 49 can, so **a bar
stated as an absolute share gets harder as the grid gets finer**. Arm B's maps
localise — that is the +27.5 pp — and every one of them was being refused and
served as a plain unmarked photo. Found by an end-to-end HTTP check, not by the
270 unit tests, which used a test double whose map had a single positive patch.

The bar is now **relative to a flat map of the same size**: the top three patches
must hold at least **1.5×** the mass they would hold if every positive patch were
equal. Same question, asked in a way that does not depend on the grid.

| map | median concentration | kept at 1.5× |
|---|---|---|
| CLIP query-conditional | 3.20× | 96.2 % |
| DINOv2 patch similarity | 3.03× | 99.4 % |
| CLIP unconditional | 1.24× | 2.2 % |

The threshold was chosen from a measurement rather than by eye: **1.5 is the
smallest round value that refuses at least 95 % of the map family measured at
chance** (arm A, 97.8 % refused). That the unconditional map is now almost always
refused is the correct outcome — a map indistinguishable from a random patch
should not be painted over a photograph.

This makes the text path slightly stricter, 99.3 % of maps drawn to 96.2 %. The
maps it stops drawing are the flattest ones, which is the case `is_informative`
was added for. **No published number moves**: the pointing game scores the hottest
patch whether or not an overlay would have been drawn, and `evaluate_heatmap.py
--arm 2` still rewrites its artifact byte-for-byte.

## What this does not say

**These numbers are not comparable to 17.5 / 59.0 / 80.5** in
[heatmap-localisation.md](heatmap-localisation.md). Those are the CLIP
*query-conditional* map on the *text* path, which this work does not touch and
which remains unchanged. This protocol queries with a picture; that one queries
with a word. That arm B's 25.0 % on small objects is above the text map's 17.5 %
is **not** evidence that DINOv2 explains better than CLIP — it is two different
questions with two different query modalities, and the projects are only as
comparable as their strata.

**The win cannot be attributed to the model or to the conditioning.** Arm B
differs from arm A in both at once, deliberately, because arm A is the shipped
alternative rather than a laboratory control. A study isolating the two would need
a third arm, and no such arm was registered.

**The benchmark queries with a tight crop of one object; the product queries with
whatever the user uploads**, usually a whole scene. This measures object-level
localisation. It does not measure what happens when someone uploads a landscape.
That gap was written into the protocol before the run, not discovered after it.

## The handicap arm B paid and still won

DINOv2 resizes the short side to 256 and centre-crops 224, discarding a border on
all four sides; CLIP resizes to 224 and crops only the long axis. So arm B's crop
is strictly smaller, and **24 of the 200 small objects in the reporting half fall
entirely outside it** and are unreachable by any arm-B map — scored as misses.
Arm A loses none of them. The +19.5 pp on small objects is therefore measured
against a handicap, not in spite of one being ignored.

This is also why the registered fallback existed: had arm B lost overall but won
on the objects reachable under both crops, the conclusion would have been *the
crop is discarding the objects*, needing its own registration. It did not lose, so
that clause never fired.

## Reproducing

```
python scripts/evaluate_dino_saliency.py --arm a
python scripts/evaluate_dino_saliency.py --arm b
python scripts/evaluate_dino_saliency.py --compare
```

Both arms cache their maps in `runs/dino-saliency-cache.npz` and rewrite
`runs/dino-saliency-arm{a,b}.json` and `runs/dino-saliency-verdict.json`. A re-run
must leave `git diff` empty.

---

# Addendum, 2026-09-06 — arm C lost, and the defect was in the renderer

Arm B ships and its maps looked wrong: a rainbow wash across the whole photograph
with a regular lattice of blobs. Both facts were true at once, which is the
finding.

## Arm C, registered then measured, does not ship

The diagnosis was that scoring each patch of a result against the query image's
**CLS token** — a global summary — makes a diffuse map. Arm C replaced it with a
dense patch-to-patch correspondence, `max_j cosine(result_patch_i, query_patch_j)`.

| | arm B (ships) | arm C |
|---|---|---|
| hit rate, reporting half | **51.8 %** | 16.8 % |
| concentration, median | 3.03× | **6.17×** |

**Paired difference −35.0 pp, 95 % CI [−39.2, −30.7].** Arm C falls *below its own
control* on two strata: 0.5 % against 1.5 % on small objects, 2.0 % against 10.8 %
on medium.

**The diagnosis was half right, and the registered rule is what caught it.** Arm C
is genuinely 2.04× more concentrated — condition 2 passed — and it points at the
wrong thing. The mechanism: `max` over the query's patches includes the exemplar
crop's own **background**, and background matches background almost perfectly, so
the peak lands on sky. Measured: arm C's hottest patch falls in the top third of
the image **51.0 %** of the time against arm B's 24.3 %, and in the outer border
34.4 % against 20.6 %.

Had only the pointing game been checked, arm C would have been rejected without
anyone learning why. Had only concentration been checked, a map that is worse than
chance on small objects would have shipped because it looked tidier. **Neither
metric alone was sufficient, and the second one existed only because the first had
been caught being blind.**

## Where the defect actually was

Not in the scores. In the renderer.

`generate_heatmap` blended a fixed `alpha = 0.45` across the entire crop, and the
JET colormap maps **zero to solid blue**. So every pixel of the crop was repainted
whatever its salience: a diffuse map became a blue wash, and its mid-range values
became the lattice of green and yellow blobs.

**Opacity now follows the value** — `alpha × value` — so a cold region shows the
photograph and only a genuinely high patch is painted. `RENDER_VERSION` 4 → 5.

This is a monotone transform applied after scoring, so it cannot move a measured
number, and that was checked rather than asserted: `evaluate_heatmap.py --arm 2`,
`evaluate_dino_saliency.py --arm b --compare` and `evaluate_image_search.py
--space dinov2` all rewrite their artifacts byte-for-byte afterwards. The
pointing game reads the argmax of the scores and never sees a rendered pixel.

`media/dino-saliency-before-after.png` is the same map under both renderers.

## A caveat on the byte-for-byte claim

During this work one run of `evaluate_image_search.py --space dinov2` produced a
different result for **1 of 500 queries** (P@10 0.0 → 0.1, mean 0.8088 → 0.8090).
Three subsequent runs reproduced the committed artifact exactly, and the evaluator
imports nothing that changed. Cause not established. The reproducibility property
holds in every other observation, and is now recorded as *observed to fail once*
rather than absolute.


---

# Addendum 2, 2026-09-06 — the peak was right, the floor was being painted

The first render fix (opacity following the value) was not enough. Reported again
on `000000543528`, an aeroplane against sky: warm blobs scattered across the sky
on a regular lattice, the aeroplane itself barely marked.

## What it was not

Two hypotheses were tested and both are dead.

**Not DINOv2's high-norm artifact tokens.** Measured on that exact image: max
patch-token norm is **1.03×** the median. There are no outlier tokens to blame.
(The first test of this used an indoor scene, which has no large uniform region —
precisely where artifacts would appear. Testing a hypothesis on a sample that
cannot exhibit it is not a test.)

**Not "the map ignores the query and highlights whatever dominates".** That would
have explained the shape of arm B's results exactly — strong on large objects,
weak on small — so it was checked. Over 300 objects, scored with the correct
exemplar against a deliberately mismatched one:

| exemplar | hit rate |
|---|---|
| correct | **34.0 %** |
| mismatched | 8.7 % |

The query is worth **+25.3 pp**. The map is genuinely conditioned on it.

## What it was

The peak was always in the right place. On `000000543528`, with five different
aeroplane images as the query, the hottest patch landed **inside the aeroplane's
box all five times** — peak values +0.11 to +0.20.

The defect was that those peaks sat on a busy floor, and the renderer scaled the
display from **zero** to the maximum. A saliency map's zero is not a meaningful
floor: CLIP's map is not centred at all, and DINOv2's is centred by construction,
so every patch merely above average was mapped into the middle of the colormap.
A sky full of slightly-above-average patches became green and yellow blobs, and
the actual peak became one mark among many.

**The display now scales from the map's own bulk**: the floor is
`mean + 1.5 × std`, so a patch has to stand out from its own map to get any colour
at all. Calibrated rather than chosen — over 400 maps of each kind, 1.5 σ is where
the two families paint the same share of the crop, **6.1 %** for CLIP's text map
and **7.4 %** for DINOv2's, so one rule serves both without a per-method constant.

| painted share of the crop | CLIP text | DINOv2 |
|---|---|---|
| scaling from zero (before) | 36.7 % | 46.9 % |
| from mean + 1.0 σ | 8.2 % | 15.6 % |
| **from mean + 1.5 σ** | **6.1 %** | **7.4 %** |
| from mean + 2.0 σ | 4.1 % | 3.1 % |

`display_scale` is monotone, so the hottest patch stays the hottest and no
localisation figure can move. Verified: `evaluate_heatmap.py --arm 2`,
`evaluate_dino_saliency.py --arm b` and `--compare` all rewrite their artifacts
byte-for-byte. `RENDER_VERSION` 5 → 6.

## The lesson this cost twice

Three times now the map has been wrong in a way the pointing game could not see,
because **the pointing game scores one patch and says nothing about the other
255**. Arm C was rejected by it correctly; this defect was invisible to it
entirely. A metric that reads a single pixel of the output cannot be the only
check on a picture.
