# What the corpus can and cannot be asked

Measured 2026-09-06. `scripts/measure_corpus_scope.py`, artifact
`runs/corpus-scope.json`. Reproducible: a re-run rewrites it byte-for-byte.

## Why this was measured

A search for **"a person welding metal"** returned ten photographs, none of them
related to welding. That reads as a ranking failure. It is not one: **no image in
the corpus depicts welding**, so the engine returned the ten nearest available
photographs, which is what it is built to do. There is no threshold below which it
returns nothing, and [score-scale.md](score-scale.md) shows why there cannot be —
a top-1 score for a real query (0.27–0.35) overlaps the range for a meaningless
one (0.24–0.29).

That raised the real question, which is not about the ranker at all: **what can
this corpus be asked?**

## The measurement

MS-COCO val2017 as served: 5 000 images, 25 014 captions, 80 annotated
categories, 6 945 distinct caption words after stopwords.

Each subject is scored the same way — the fraction of the 5 000 images whose
captions mention it — so the two rows are directly comparable.

| subject | n | 10th pct | **median** | 90th pct |
|---|---|---|---|---|
| the 80 COCO categories | 80 | 0.40 % | **1.56 %** | 3.60 % |
| every other caption word | 6 854 | 0.02 % | **0.04 %** | 0.40 % |

**A 39× gap between the medians.** Measured from annotation boxes rather than
caption text the categories look wider still: median **2.56 %** of the corpus, with
`person` at 53.9 %, `chair` 11.6 %, `car` 10.7 %.

### How many subjects can actually fill a page of results

The default page is 24 results drawn from a pool of 50. A subject needs enough
images in the corpus for a page to be fillable at all:

| appears in ≥ N images | words outside the 80 categories | share |
|---|---|---|
| 10 | 1 157 of 6 854 | 16.9 % |
| 24 | 590 | 8.6 % |
| 50 | 305 | **4.4 %** |

**83 % of the vocabulary COCO's own annotators used to describe these very images
occurs in fewer than 10 of them.** Not obscure terms — the words in the captions of
the corpus itself.

## The conclusion, stated as a property rather than a defect

**COCO is not a general photo corpus that happens to label 80 things. It is a
corpus built *about* those 80 things.** Its images were collected by searching for
those categories in context, so the categories are 1–6 % of the corpus each and
everything else falls off a cliff.

This is a property of the dataset at **any** size, and that was checked rather than
assumed. In COCO train2017 — 118 287 images, 24× larger, same collection process:

| term | images in train2017 | share |
|---|---|---|
| weld | **2** | 0.0017 % |
| welder | 0 | — |
| blacksmith | 1 | 0.0008 % |
| surgeon | 4 | 0.0034 % |
| telescope | 8 | 0.0068 % |
| wedding | 307 | 0.26 % |
| pizza *(a COCO category)* | 3 068 | **2.59 %** |
| bus *(a COCO category)* | 6 633 | **5.61 %** |

Twenty-four times more images buys two welding photographs. **Scaling the corpus
does not widen its domain.** (Reproduce by fetching the full
`annotations_trainval2017.zip`, which is 241 MB against the 7 MB val-only copy in
`data/`; this repository keeps the small one.)

## What this does and does not license saying

**Says:** the system answers queries about the everyday objects and scenes COCO was
built around, and degrades to nearest-neighbour behaviour outside them. Roughly
1 in 20 of the other words in its own captions has enough images behind it to fill
a page.

**Does not say** the ranker is weak. The caption benchmark lands within a point of
published zero-shot CLIP ViT-B/32 on COCO 5k, which is the evidence the pipeline is
correct. Two separate limits are in play and must not be merged: the two-term
weakness (P@10 **15.1 %**) is CLIP's compositional failure and is corpus-independent;
this one is the corpus's domain and is model-independent.

**Does not say** anything about the score. The interface cannot detect an
out-of-domain query and say "nothing here matches", because the score
distributions overlap. The scope is stated up front instead, which is the only
honest option available.

## Considered and rejected

- **COCO train2017, 118 k images.** Rejected on the table above: same domain.
- **ImageNet-1k.** Rejected on shape, not size. It has no captions, so the caption
  benchmark — the strongest evidence the pipeline is correct — could not be run at
  all; one dominant object per image, so the two-term stratum could not exist and
  the pointing game's size strata would collapse; and **three of its 1 000 classes
  are people** (`ballplayer`, `groom`, `scuba diver`), so it does not answer the
  query that prompted this either. At 1.28 M images it is ~29 GB of index and
  thumbnails at this project's measured 22.6 KB per image; subsampled to a
  deployable 5 000 it would hold about five images per class.
- **Open Images V7** — ~20 000 image-level label classes, boxes on 1.9 M images,
  localized narratives usable as captions. **This is the option that would actually
  widen the domain**, and it is recorded as further work rather than done: it
  invalidates every number in `SUPERVISOR_REPORT_STAGE2.md` while the submission is
  under review.

## Reproducing

```
python scripts/measure_corpus_scope.py
```
