# Chair and person: two more categories that miss their band, and one thing tried that made it worse

**Date** 2026-09-09 · **Data** `runs/heatmap-arm2.json`, `runs/heatmap-sample.json`,
`runs/heatmap-saliency-cache.npz` · **Reproduce**
`python scripts/diagnose_heatmap_category.py --category chair --stratum medium --render --against person "a person sitting" floor`
and the same with `--category couch --against person "a person sitting" cushion`.

## The observation

Same method as `heatmap-refrigerator.md`: break the pooled hit rate down by category and
flag anything a binomial test says does not belong in its band. Two new categories clear
that bar; two more are noted but too small to diagnose.

| category | stratum | n | hits | rate | p(≤k \| band rate) |
|---|---|---|---|---|---|
| **chair** | medium | 23 | 4 | 17 % | **0.000** |
| **person** | large | 107 | 74 | 69 % | **0.001** |
| keyboard | medium | 6 | 1 | 17 % | 0.043 |
| book | medium | 5 | 1 | 20 % | 0.091 |
| couch | medium | 11 | 4 | 36 % | 0.106 (not significant) |
| couch | large | 10 | 7 | 70 % | 0.270 (not significant) |

Keyboard and book have the same n problem the appliance generalisation table in
`heatmap-refrigerator.md` already flagged: too few objects to carry a claim, not diagnosed
further here. Couch does not clear its own band's significance bar despite looking like a
chair-shaped problem at a glance — diagnosed anyway below, because it shares chair's
"someone is sitting on it" shape, and the answer is informative: it isn't the same defect.

## Chair: the map answers a different, related question

Every rendered miss shows the same shape: the hot patch sits on the **person occupying the
chair**, not the sliver of chair visible around them (`runs/chair/000000468501.png`,
`runs/chair/000000481390.png` — a Wii-playing scene and a basketball sideline; in both, the
chair's ground-truth box is mostly hidden behind or under a person, and the argmax lands on
that person).

Query-swap probe, same 23 medium chair objects, `--against`:

| query pair | map correlation |
|---|---|
| chair vs person | +0.487 |
| **chair vs "a person sitting"** | **+0.680** |
| chair vs floor | +0.411 |

| query | hits inside the **chair's own** box |
|---|---|
| chair | 4 / 23 |
| person | 2 / 23 |
| **"a person sitting"** | **7 / 23** |
| floor | 1 / 23 |

Querying `"a person sitting"` lands inside the chair's ground-truth box more often than
querying `chair` does. CLIP's `chair` representation is entangled with the person using
it, which is consistent with the training distribution: a photographed chair is almost
always occupied, so the region that "looks like chair" to the model includes the person on
top of it.

**Couch does not show this.** Same probe, 24 couch objects across all three strata:

| query pair | map correlation |
|---|---|
| couch vs person | +0.450 |
| couch vs "a person sitting" | +0.478 |
| **couch vs cushion** | **+0.801** |

Couch's dominant correlate is its own cushion, not the person on it. Its below-band rate
(36 % medium, 70 % large) is consistent with ordinary small-*n* noise, not the chair
defect — which is also why it never cleared the significance bar above. Different
category, different failure, and in this case arguably no failure at all.

## Person, large: three unrelated causes behind one number

`person`/large has *n* = 107, so its 12-point shortfall (69 % vs 81.8 % band) is real, not
noise. Rendering the misses (`runs/person-large-misses/`) turns up three different things,
not one:

1. **`000000274066`** — five person boxes in frame (surfers on a beach), all five missed.
   The hottest patch sits on background water glare, off every box.
2. **`000000255483`** — a grayscale archival document photograph (hands over typed pages).
   Out of CLIP's training distribution for a natural photo; the map fires on a dark object
   near the top of frame instead of the barely-visible person.
3. **`000000080273`** — a snowboarder filling most of the frame. The hot patch sits just
   outside the box edge. This one is a 7×7 grid-quantisation artefact on the point-in-box
   metric, not a rendering defect: the *drawn* overlay is still warm across essentially the
   whole person, the pointing game just checks one patch centre and that centre happens to
   fall a few pixels past the box line.

Cause 3 does not need fixing — the picture is already right, the metric is being asked a
question finer than a 7×7 grid can answer. Causes 1 and 2 are the same kind of thing
`heatmap-refrigerator.md` already named: gradient×activation is not object-centric, it
finds whatever is most textured/high-gradient in the crop, and neither a glare patch on
open water nor a scanned page has an object at that resolution to compete with.

## What was tried, and lost: subtracting the generic-salience baseline

Hypothesis: if a distractor patch (water glare, a chair's occupant) is salient
*regardless of query*, subtracting the query-independent saliency should suppress it and
let the weaker, query-specific signal win.

The unconditional attention-rollout map (`CLIPEncoder.get_image_attention`, already used
elsewhere in this project and separately measured at 51.0 % vs a 50.4 % control — barely
above chance on its own) is exactly that query-independent baseline. Tested:
`contrastive = zscore(gradact_map) - alpha * zscore(rollout_map)`, argmax re-scored, over
**all 600 tuning-split objects** (not the failing subset — the whole population, to catch
regressions):

| alpha | small | medium | large | chair/medium | couch | person/large |
|---|---|---|---|---|---|---|
| 0.00 (baseline) | 17.0 % | 60.0 % | 83.0 % | 12.5 % | 71.4 % | 73.3 % |
| 0.50 | 16.0 % | 58.5 % | 83.0 % | 12.5 % | 71.4 % | 71.7 % |
| 1.00 | 16.0 % | 55.0 % | 80.5 % | 12.5 % | 71.4 % | 66.7 % |
| 2.00 | 9.5 % | 39.0 % | 69.5 % | 12.5 % | 71.4 % | 61.7 % |

It never moves chair (flat at 1/8 the tuning subset, every alpha) or couch (identical
5/7 every alpha — the argmax patch itself never changes). It monotonically **degrades**
every stratum and person/large as alpha increases. The rollout baseline is itself close to
random, so subtracting it adds noise to a map that was already better left alone. **Not
adopted at any alpha; no code changed.**

This is the fourth measured attempt at improving this map that has lost outright, after
channel-weighted Grad-CAM (`HOME.md`, +0.8 pp, CI crossed zero), patch-to-patch
correspondence (below its own control), and the stricter concentration threshold (killed
adaptive coverage). Four different ideas, same result, is itself the finding: this is
CLIP ViT-B/32's own semantic resolution at a 7×7 grid, not a defect reachable by
re-processing the map it already produces.

## What follows

- **Nothing to fix in the renderer or the pipeline.** Every miss inspected here has correct
  crop geometry, a non-empty map, and normal `top3_mass` — same clean bill of health
  `heatmap-refrigerator.md` gave the appliance case.
- **Chair and person/large are real, honestly-reported limitations of the text saliency
  method**, not bugs. They belong next to the refrigerator finding as scope, not as open
  defects.
- The only lever nobody has measured yet is native resolution — a finer patch grid via a
  higher-resolution CLIP input, the same move that worked for the DINOv2 image path. That
  is a pre-registration-sized experiment on its own, not a re-processing trick, and is
  recorded as further work rather than attempted here.
