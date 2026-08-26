# Prompt templating — measured, and left off

**Outcome: the default stays `off`.** Templating did not improve the pre-registered
primary endpoint, and the single-template form measurably *regressed* the
single-noun queries that the demo depends on.

Run 2026-08-25/26. Protocol: [PART1_PROTOCOL.md](PART1_PROTOCOL.md) §5, decision
rule fixed in commit `ab4c677` before any of these numbers existed.

## What was added

`encode_text()` tokenized the raw query string; there was no template and no
ensemble anywhere in the repo — not in the backend, not in the evaluator, not in
the indexing notebook. `PROMPT_TEMPLATE_MODE` now selects one of three behaviours,
applied inside `CLIPEncoder.encode_text` so the evaluator and the served path
expand a query identically:

| mode | what a query becomes |
|---|---|
| `off` | `dog` |
| `single` | `a photo of a dog.` |
| `ensemble` | 7 wordings, encoded separately, unit vectors averaged, renormalised |

The ensemble arm exists because the published CLIP zero-shot gains come from
ensembling. Testing one template alone could not have distinguished "templating
does not help here" from "one template was too weak".

Grad-CAM tokenizes the query separately and is unaffected. Image embeddings are
untouched — only the query side changes.

## Method

Both benchmarks, three conditions, identical queries in every condition, compared
as **paired samples** with a bootstrap confidence interval over the per-query
differences (10 000 resamples, seed 20260825).

Mean-versus-mean would not have been enough. The unpaired 1σ standard error on
caption R@1 at n = 2000 is about 1.0 pp, which is larger than every effect below.

```
python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json \
    --template {off,single,ensemble} --save-scores runs/phrase-<mode>.json
python scripts/evaluate_retrieval.py --n 2000 \
    --template {off,single,ensemble} --save-scores runs/caption2k-<mode>.json
python scripts/compare_runs.py runs/phrase-off.json runs/phrase-single.json --by-stratum
```

The caption arm runs 2000 queries rather than all 5000 — an ensemble pass encodes
seven sentences per query, and 35 000 CPU encodes buys nothing the paired test at
n = 2000 does not already resolve. Its absolute R@1 (29.1 %) therefore differs
slightly from the 5000-query baseline (30.4 %); the comparison is paired *within*
the arm, so that offset does not affect any verdict.

## Phrase benchmark — the primary endpoint

`off` → `single`:

| stratum | metric | off | single | delta | 95 % CI | verdict |
|---|---|---|---|---|---|---|
| single | P@5 | 88.9 % | 85.7 % | −3.17 | [−6.35, −0.32] | **regressed** |
| single | P@10 | 86.3 % | 84.3 % | −2.06 | [−4.13, −0.16] | **regressed** |
| single | hit@1 | 90.5 % | 93.7 % | +3.17 | [−4.76, +11.11] | no detectable change |
| pair | P@10 | 15.1 % | 14.6 % | −0.50 | [−1.46, +0.42] | no detectable change |
| head | P@10 | 63.3 % | 63.3 % | −0.00 | [−10.67, +11.33] | no detectable change |

`off` → `ensemble`:

| stratum | metric | off | ensemble | delta | 95 % CI | verdict |
|---|---|---|---|---|---|---|
| single | P@10 | 86.3 % | 85.2 % | −1.11 | [−3.33, +0.95] | no detectable change |
| single | hit@1 | 90.5 % | 95.2 % | +4.76 | [−1.59, +12.70] | no detectable change |
| pair | P@10 | 15.1 % | 14.5 % | −0.58 | [−1.67, +0.46] | no detectable change |
| head | P@10 | 63.3 % | 68.0 % | +4.67 | [−2.67, +12.67] | no detectable change |

## Caption benchmark — the secondary endpoint

n = 2000, both templates, every metric:

| comparison | R@1 | R@10 | MRR | verdict |
|---|---|---|---|---|
| off → single | 29.1 → 28.4 % | 65.5 → 66.1 % | 0.409 → 0.406 | no detectable change on any metric |
| off → ensemble | 29.1 → 28.1 % | 65.5 → 65.7 % | 0.409 → 0.403 | no detectable change on any metric |

Every confidence interval spans zero. The widest point estimate is −1.05 pp on R@1
under the ensemble, with a CI of [−2.35, +0.20].

## Decision

The pre-registered rule: flip the default only if phrase-set P@10 improves **and**
the caption set does not regress.

Phrase-set P@10 did not improve under either condition. **`PROMPT_TEMPLATE_MODE`
ships `off`.** No iteration, no third template family, no enabling because a
hit@1 number looked encouraging.

## What this is evidence of

**Templating is not free here, and the plan's expectation was half right.** The
plan predicted a larger effect on the phrase set than the caption set. The only
detectable effect anywhere *was* on the phrase set — and it was negative, on the
single-noun stratum, which is the case the demo leans on hardest.

**A plausible reading of the split.** Under `single`, single-noun hit@1 rose 3.2 pp
while P@10 fell 2.1 pp, and under `ensemble` hit@1 rose 4.8 pp with P@10 flat. Both
movements are individually inside noise, but they point the same way in both
conditions: wrapping a bare noun in `a photo of a …` seems to sharpen the very top
of the ranking while blurring positions 2–10. That is a hypothesis this data cannot
settle — the single-noun stratum is 63 queries and the intervals are wide. It is
recorded as a thing to test, not a finding.

**The ensemble is not obviously worse than the single template, and is safer.** If
templating is ever revisited, `ensemble` is the arm to revisit: it never regressed
anything, whereas `single` regressed single-noun precision.

**Null results are cheap to get wrong.** Read as two means, `off` → `ensemble`
caption R@1 "dropped 1.0 pp" and `single` phrase hit@1 "gained 3.2 pp" — both
narratable, neither real. The paired CIs are what make this write-up short.

## Cost, if it were ever enabled

Query-side only; the index is unaffected, so no re-indexing.

`single` is free: 2000 caption queries encoded in 90.9 s against 96.1 s for `off`,
i.e. the same, since one sentence is still one tokenize.

`ensemble` costs 7 encodes per query. Measured on this CPU, batched at 256:

| condition | 2000 caption queries | per query |
|---|---|---|
| `off` | 96.1 s | 48.1 ms |
| `single` | 90.9 s | 45.5 ms |
| `ensemble` | 758.7 s | 379.4 ms |

That is 7.9× — and it would land on top of a retrieval step that takes 6.7 ms, so
text search would become an encoder benchmark. These figures are *batched*; a live
server encodes one query per request and would do worse per query, not better. On a
free-tier demo box, the cost alone argues against enabling it, and there is no
measured benefit to weigh against it.
