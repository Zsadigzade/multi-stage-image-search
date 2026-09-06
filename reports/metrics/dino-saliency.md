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
