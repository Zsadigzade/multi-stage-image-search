# Baseline — short-phrase → image retrieval

**First measurement of what the product actually does.** Every accuracy number this
project has published until now scored full COCO captions. The search box takes
short phrases, and nobody had ever measured those.

Run 2026-08-25. Protocol: [PART1_PROTOCOL.md](PART1_PROTOCOL.md). Raw per-query
scores: `runs/phrase-off.json`. Console output: `runs/phrase-off.log`.

## Command

```
python scripts/build_query_set.py
python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json \
    --template off --save-scores reports/metrics/runs/phrase-off.json
```

| | |
|---|---|
| Query set | `eval/phrase_queries_v1.json`, 318 queries, seed 42, committed |
| Ground truth | COCO instance annotations, read from `annotations_trainval2017.zip` |
| Index | 5000 entries, id-hash `sha256 3b4ea1d567a37f2d…` (asserted by the evaluator) |
| Encoder | CLIP ViT-B/32, CPU |
| Prompt template | `off` |
| Wall-clock | 1.3 s to query (4.1 ms/query) |

## Why recall is not reported here

An image is relevant when its instance annotations contain the queried category, so
relevance is **set-valued**, not a single correct answer. Measured over the indexed
5000: the median category covers 127 images, `person` covers 2693.

Recall@10 for a median query therefore has a ceiling of 10/127 = **7.9 %** even for
a flawless ranker. The metric would read as catastrophic failure while describing
perfect behaviour. P@10 and hit@1 are reported instead, per stratum, and the strata
are never pooled — with relevant-set sizes spanning 8 to 2693, a pooled mean would
track query difficulty rather than ranking quality.

## Result — verbatim

```
index: 5000 images, sha256 3b4ea1d567a37f2d
phrase mode: 318 queries from eval/phrase_queries_v1.json
template: off

CLIP ViT-B/32 on cpu
queried in 1.3s (4.1 ms/query)

metric           stage 1   + stage 2
------------------------------------
p@5                33.8%       33.8%
p@10               31.5%       31.5%
hit@1              40.6%       40.6%

stratum       n  mean |R|       p@5      p@10     hit@1
-------------------------------------------------------
head         15       483     68.0%     63.3%     73.3%
pair        240        18     17.2%     15.1%     25.4%
single       63       117     88.9%     86.3%     90.5%

stage 2 changed the top 10 for 0/318 queries (0.0%)
```

The "all queries" row exists only because the tool prints it. **It should not be
quoted.** It is 240 hard pair queries dragging down 63 easy single ones; the number
means nothing on its own. The stratum table is the result.

## Reading it

**Single-noun queries are strong.** `dog`, `pizza`, `zebra`: P@10 86.3 %, hit@1
90.5 %. Nearly nine of the top ten results genuinely contain the queried object.
This is the case a demo exercises, and it works.

**Head categories are weaker than single ones, which is the interesting part.**
`person`, `chair`, `car` score P@10 63.3 % despite being the *easiest* possible
targets — they are present in hundreds or thousands of images, so even random
ranking scores well. CLIP does worse on them than on rarer, more distinctive nouns.
The plausible reading is that a query like `chair` names something that is almost
always incidental in a photo rather than its subject, and CLIP ranks by what an
image is *about*. Worth stating in the report: the most common demo query is not
the best-served one.

**Pair queries are the real weakness.** `dog and couch`, `cup and vase`: P@10
15.1 %, hit@1 25.4 %.

**Corrected 2026-09-07.** This paragraph previously read *"Mean |R| for this stratum
is 18, so ten relevant results exist for essentially every pair query and a perfect
ranker would score P@10 = 100 %."* **The mean was hiding the ceiling.** `PAIR_MIN` is
5, so the stratum admits queries with as few as five relevant images, and P@10 divides
by 10 whatever |R| is. **97 of the 240 pair queries — 40.4 % — have fewer than ten
relevant images**, and the stratum's mean P@10 ceiling is **87.0 %**, not 100 %.

This is the same error the protocol was written to avoid: PART1_PROTOCOL §1 dropped
Recall@K from this set precisely because the median category's relevant set caps
Recall@10 at 7.9 %, and then the *mean* of |R| was quoted here as if it bounded the
per-query cap. A sentence that names a ceiling is a claim that it was computed.

`evaluate_retrieval.py` now prints `p@10 max` beside every stratum, so the number
cannot be omitted again, and two tests pin it.

**The conclusion does not change.** 15.1 % against a reachable **87.0 %** is still not
a ceiling effect — it is a genuine failure to compose. CLIP retrieves images matching
one term or the other, and rarely both.

This is a known property of CLIP's single-vector text embedding rather than a bug
in this pipeline, but it is now measured on this index rather than assumed, and it
is the honest answer to "what does this system not do well".

## Stage 2, again

Zero reorders in 318 queries. Consistent with 1 reorder in 5000 caption queries
([baseline-caption-eval.md](baseline-caption-eval.md)) and with Part 3's capture
from the deployed container. Stage 2 is a correctness pass, not a reranker.

## Limits of this benchmark

- Ground truth is *object presence*, not *what the picture is about*. An image with
  a barely visible dog counts as relevant to `dog`.
- Pair relevance is **co-occurrence**, never spatial relation. That is why the
  queries are phrased `dog and couch` rather than `dog on a couch` — the phrasing is
  held to what the ground truth can verify.
- 63 single and 15 head queries are small strata; their confidence intervals are
  correspondingly wide, and any comparison against them is paired for that reason.
- The 80 COCO categories are a narrow slice of what someone might type. Nothing here
  measures attributes (`red car`), actions (`man surfing`), or scenes (`sunset`).
