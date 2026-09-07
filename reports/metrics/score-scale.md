# The result score, and why it stopped being a percentage

Script: `../../scripts/measure_score_anchors.py`. Raw output: `runs/score-anchors.json`.
Seed 42, the 5000-image val2017 index. **Text anchors are CLIP ViT-B/32; image
anchors are DINOv2 ViT-B/14**, because that is the space that answers image queries.
Re-measured 2026-09-01 when DINOv2 replaced CLIP there; this document quoted the
pre-DINOv2 image rows until 2026-09-07 while the API served the new ones.

---

## The defect

Every result card rendered `score * 100` with a percent sign, where `score` was the
raw cosine similarity between the query embedding and the image embedding.

A cross-modal CLIP cosine does not live on 0..1. Text and image embeddings occupy
different regions of the shared space, so the whole usable range on this index is
about **0.23 to 0.35**. Two consequences, both visible on screen:

- Every card showed a number in the twenties or low thirties, and the ten results on
  one page spanned about 0.01 — so after rounding to a whole percent, **most pages
  showed the same number on every card**.
- A query that means nothing still showed about 24 %, against 34 % for a good match.
  The badge implied a confidence the model never expressed.

## Measured distributions

Text queries are the 318 phrases of `eval/phrase_queries_v1.json`. The nonsense
control is 200 pronounceable non-words (`kazor mib`, `vunquep dris`), so the tokeniser
sees word-shaped input rather than punctuation. Image queries are 500 stored
embeddings used as queries; the control is 5000 random image pairs.

| distribution | n | p01 | p50 | p99 |
|---|---|---|---|---|
| text, real phrase, top-1 | 318 | 0.2697 | 0.3044 | 0.3473 |
| text, nonsense, top-1 | 200 | 0.2383 | 0.2662 | 0.2924 |
| image → image, top-1 (**DINOv2**, served) | 500 | 0.2976 | 0.6098 | 0.9015 |
| image, random pair (**DINOv2**, served) | 5000 | −0.0716 | 0.0129 | 0.3211 |
| image → image, top-1 (CLIP, superseded) | 500 | 0.6636 | 0.8151 | 0.9491 |
| image, random pair (CLIP, superseded) | 5000 | 0.2673 | 0.4671 | 0.7131 |

**Read the first two rows together.** The weakest real phrase (p01 0.2697) scores
below the strongest nonsense query (p99 0.2924), and nonsense at p99 is not far from
real phrases at p50. The distributions overlap substantially. **The score cannot
reliably tell a weak real query from a meaningless one**, and any display that implies
otherwise is overclaiming. This is a property of the modality gap, not a bug, and it
is the reason the raw number is now shown next to the bar rather than replaced by it.

**Text and image are not the same quantity.** Image-to-image is within one modality
and runs 0.30–0.90 in DINOv2's space; text runs 0.27–0.35. On one shared scale every image search would
look perfect and every text search would look broken, so the two modes carry separate
anchors.

## The anchors

| mode | floor | ceiling | space |
|---|---|---|---|
| text | 0.2662 | 0.3473 | CLIP ViT-B/32 |
| image | **0.0129** | **0.9015** | **DINOv2 ViT-B/14** |

These are the values in `runs/score-anchors.json`, which is what `/api/stats` serves
and what every result bar is drawn from. The rows above them show what the same
measurement said in CLIP's image space, and the gap between the two floors is the
point: **two unrelated photographs score 0.4671 in CLIP's image space and 0.0129 in
DINOv2's.** CLIP's image embeddings carry a large shared component; DINOv2's are
near-orthogonal when the images are unrelated. A floor copied from the wrong space
would put every image result near the top of its bar.

The floor is the median score of a query with no match — the p50 of nonsense for text,
the p50 of random pairs for image. The ceiling is the p99 of real top-1 scores, a
percentile rather than a maximum so one outlier cannot stretch the scale.

A bar drawn between them reads empty for a result indistinguishable from noise and
full for one as good as this index produces. That is a position on a measured scale,
not a probability, which is why the cosine is printed beside it.

Consequences worth expecting: `person` scores 0.2521 top-1, below the text floor, so
it renders as an empty bar. That is the honest reading — by cosine, `person` against
this corpus scores at the nonsense level, and the phrase benchmark agrees that head
categories are the weak stratum (P@10 63.3 % against 86.3 % for single nouns).

## Where they live

`reports/metrics/runs/score-anchors.json`, read once at import by
`backend/score_scale.py` and served on `/api/stats` as `score_anchors`. Deliberately
not constants in a component: a number pasted into JSX cannot be re-derived and
becomes wrong the moment the index or the model changes, with nothing to catch it.

If the file is absent — a deployment can ship without `reports/` — the API reports
`null` and the frontend shows the raw cosine alone. An absent scale is reported as
absent rather than replaced with a plausible default, for the same reason
`/api/stats` reports the loaded rerank model rather than the configured one.

## Also fixed

`ImageCard` marked a "top result" with `rerank_score >= 0.9`. **No text search has ever
satisfied that**: the highest cosine measured anywhere on this index is 0.3473, so the
star and the ring were dead code for every text query and could only fire on
image-to-image. The threshold is now a position on the measured scale.

## Reproducing

```powershell
python scripts/measure_score_anchors.py
```

About 30 seconds on CPU. Rerun it whenever the index or the retrieval model changes;
the anchors describe that pair and nothing else.
