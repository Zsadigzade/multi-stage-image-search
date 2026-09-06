# DINOv2 saliency on the image-query path — result

Run 2026-09-06 under [DINO_SALIENCY_PROTOCOL.md](DINO_SALIENCY_PROTOCOL.md),
registered in `00b0de6` before either arm was computed. **Arm B ships.**

## What was being compared

Not "is the DINOv2 map good". The question was narrower and is the only one the
arms can answer: **is the map an image query gets now better than the map an
image query got before.**

| arm | what it is | grid | conditioned on |
|---|---|---|---|
| A | what shipped: `CLIPEncoder.get_image_attention` | 7×7 | **nothing** |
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

**Read the arm A row for large objects: 51.0 % against a 50.4 % control.** The map
that an image query has been getting is, for large objects, statistically
indistinguishable from drawing a box around a randomly chosen patch. It was never
conditioned on the query — `heatmapQueryFor` returned `null` for every non-text
mode, so the request carried no query and the service fell through to CLIP's
unconditional attention. The overlay was a property of the photograph, drawn under
the impression that it explained a search.

Nothing failed while that was true. The `smoke_deploy` heatmap check byte-diffs
two queries against one image and passed throughout — for a text query. No test
covered what an *image* query received. This is the same shape as the
misregistration bug: a check that is necessary and never sufficient.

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
