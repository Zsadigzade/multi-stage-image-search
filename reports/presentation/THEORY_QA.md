# Theory and design questions, with answers

Prepared for a live defence. Grouped by where a reviewer's questions usually come from.
Every number here traces to a file in [`../metrics/`](../metrics/); the design account is
[`../TECHNICAL_REFERENCE.md`](../TECHNICAL_REFERENCE.md), and the file-by-file map is
[`CODE_WALKTHROUGH.md`](CODE_WALKTHROUGH.md).

**If one answer is remembered, make it this one:** every accuracy figure in this project
is quoted with the control it must be read against, and every experiment's decision rule
was committed before its result existed.

---

## A. CLIP and contrastive learning

**A1. What is CLIP, in one paragraph?**
Two encoders — a vision transformer and a text transformer — trained jointly on 400 M
image–text pairs from the web. For a batch of *N* pairs it computes all *N*×*N* cosine
similarities and applies a symmetric cross-entropy loss (InfoNCE) that pushes the *N*
matched pairs up and the *N*²−*N* mismatched ones down. The product is not a classifier;
it is a shared 512-dimensional space in which a sentence lands near the images it
describes.

**A2. Write the loss.**
With image embeddings *I*, text embeddings *T*, both L2-normalised, and a learned
temperature τ:

```
logits = (I @ T.T) * exp(τ)
loss   = ( CE(logits, labels) + CE(logits.T, labels) ) / 2,  labels = [0..N-1]
```

Symmetric because retrieval runs in both directions: text→image and image→text.

**A3. Why a learned temperature?**
It sets how sharply the softmax separates the positive from the in-batch negatives. Too
low and the gradient is flat; too high and training becomes unstable. CLIP learns
`logit_scale` and clamps it (at 100). This repo uses it in
`CLIPEncoder.compute_similarity`, but not for ranking — ranking is a monotone function of
the cosine, so a positive scale changes nothing about the order.

**A4. Why is the batch size important in contrastive training?**
The negatives are the *other* items in the batch. A batch of 32 768 gives each positive
tens of thousands of negatives per step; a batch of 32 gives it 31. This is the main
reason fine-tuning CLIP well on a single T4 is hard, and part of why this project uses it
zero-shot.

**A5. What does "zero-shot" mean here?**
The model was never trained on COCO, on this task, or on any label from this dataset. It
is used exactly as published. Every image vector in the index is a forward pass, nothing
more.

**A6. Why does that make matching the published baseline evidence of correctness?**
Because the failure mode of a wired-wrong pipeline is not "slightly worse". Wrong
normalisation, mismatched preprocessing, or a shuffled id map lands *far* below the
baseline. R@1 30.4 % against a published ~30 % is not a coincidence a broken pipeline can
produce.

**A7. What is the modality gap?**
Text embeddings and image embeddings occupy separate cones of the shared sphere rather
than being interleaved — a documented property of contrastively trained dual encoders.
Consequence here: a text→image cosine runs 0.24–0.35 on this index, while image→image runs
0.66–0.95. They are not the same quantity and cannot share one scale.

**A8. Why L2-normalise everything?**
So that a dot product *is* the cosine, so that ChromaDB's cosine space and the exact
re-scoring agree, and so that vector magnitude — which carries no semantic meaning here —
cannot influence ranking.

---

## B. The vision transformer, patches, and the saliency map

**B1. What does ViT-B/32 actually do to an image?**
Resize the short side to 224, centre-crop 224×224, cut into 32×32 pixel patches → a 7×7
grid = 49 patches. Each patch is linearly projected to a token; a CLS token is prepended;
positional embeddings are added; 12 transformer blocks of multi-head self-attention run;
finally **only the CLS token** is layer-normed and projected to the 512-D output.

**B2. Why does the 7×7 grid matter so much in this project?**
It is the resolution ceiling on every explanation the system can give. One patch is
1/49 ≈ 2 % of the cropped image. That single fact predicts the weakest measured number
here: small objects (<5 % of image area) are localised at 17.5 %.

**B3. B/32 versus B/16 — what would change?**
B/16 uses 16×16 patches → a 14×14 grid, four times the tokens: better small-object
localisation and usually better retrieval, at roughly 4× the attention cost. It is the
first thing to try if heatmap resolution is the goal.

**B4. How does the query-conditional heatmap work?**
Compute `s = cos(image_embedding, text_embedding)`, call `s.backward()`, and score each
patch token *p* as `Σ_d grad[p,d] · activation[p,d]` at the block 75 % of the way through
the encoder. Clip negatives, normalise, reshape to 7×7, resize **onto the centre-crop
box**, colourise, blend.

**B5. Why not read the last block?**
Because CLIP keeps only CLS at the end, so the patch tokens in the final block feed
nothing downstream and their gradient is **exactly zero** — a provably empty map. Early
blocks are noise. Block 9 of 12 reaches CLS through later layers while patch tokens still
carry gradient.

**B6. Is this Grad-CAM?**
It is the gradient×activation family, not textbook Grad-CAM. Textbook Grad-CAM
global-average-pools the gradients into per-channel weights and then takes a weighted sum
of activations. That variant *was* implemented and measured here: **+0.8 pp, 95 % CI
[−3.5, +5.2]**, and −3.5 pp on medium objects. It did not ship, and `/api/stats` reports
the method that actually runs: `gradient x activation`.

**B7. What is attention rollout, and where is it used?**
Abnar & Zuidema (2020): add the identity to each layer's head-averaged attention matrix to
account for the residual stream, row-normalise, multiply the layers together, then read the
CLS row. It is *query-independent*, and that is now measured rather than merely stated:
**51.0 % against a 50.4 % random-patch control on large objects**, i.e. a random patch. It
is the fallback of last resort, used only when there is no query of any kind.

**B7b. What explains an image query, then?**
DINOv2 — the model that ranked it. Each patch of the result is scored against the query
image's embedding, on a 16×16 grid. It replaced rollout on that path under a rule
registered before either arm ran: **+27.5 pp, 95 % CI [+23.2, +31.8]**. Its geometry is
not CLIP's — DINOv2 resizes the short side to 256 and crops 224, discarding a border on
*all four* sides — so the renderer takes a geometry object rather than a model name.

**B7c. Did you try scoring patches against the query's patches instead of its summary?**
Yes, and it lost: **51.8 % → 16.8 %**, below its own control on two strata, while being
2.04× *more* concentrated. A max over the query's patches matches the query's own
background to the target's sky. It is recorded as a rejected arm. **The tidier-looking
method has now lost three times on this project.**

**B8. How do you know the heatmap is not decoration?**
Three guards, and — importantly — none of them is sufficient alone.
*It changes with its input:* a deployment test requests the same image under two different
queries and asserts the bytes differ.
*It points at the right thing:* a **pointing game** — does the hottest patch, mapped back
through the resize and crop, land inside a ground-truth COCO box of the queried category?
1 200 objects, stratified by area, against the chance rate: 17.5 % vs 1.5 % (small),
59.0 % vs 10.8 % (medium), 80.5 % vs 50.4 % (large).
*The query is worth something:* scored with a deliberately mismatched exemplar, the image
map drops **34.0 % → 8.7 %**, so it is not merely marking whatever dominates the picture.

**B8b. What can those checks not tell you?** *(Ask me this one.)*
That the map looks right. The byte-diff passed throughout the months the overlay was drawn
92 px from where the model looked, because two queries on one image are displaced
*identically*. And the pointing game reads the **single hottest patch of 256** and is
silent about the other 255 — three separate rendering defects passed it while the picture
was visibly broken, each of them invariant under `argmax`. **A scalar computed from one
point of an artefact cannot validate the artefact.** The map is now also rendered and
looked at, and the display is scaled from the map's own distribution rather than from
zero, so a patch must stand out from its own map to be painted at all.

**B9. Why must the control be per stratum?**
Because the chance rate *is* the box-area fraction: 1.5 % for small objects, 50.4 % for
large ones. A pooled hit rate would track object size rather than map quality — and read
apart from its control the ordering inverts, since 80.5 % is only 1.6× chance while 17.5 %
is 11×.

**B10. What was the misregistration bug?**
The 7×7 grid describes CLIP's 224×224 centre crop, but the renderer stretched it across
the whole original image. On a 640×426 photo, 33.4 % of the width never reaches the model,
and the rightmost patch was painted **92 px** from where it belonged — while square and
portrait images were displaced by **0 px**. Fixing the mapping alone: **+7.8 pp, CI
[+5.3, +10.5]**.

**B11. Why did nobody see it?**
Over half the corpus rendered correctly, so the symptom read as "some results look odd".
Both heatmaps in the difference test were displaced *identically*, so that guard could
never catch it. Only external ground truth could.

---

## C. Retrieval, the index, and the pool

**C1. Why a vector database rather than a numpy matrix?**
At 5 000 vectors a brute-force matmul is genuinely fine — and that is exactly what the
Colab ceiling notebook does as a cross-check. ChromaDB is used for persistence, metadata
alongside vectors, and because the interface does not change when the corpus grows to
118 k, where brute force stops being free.

**C2. How does HNSW work?**
A navigable small-world graph in layers. Search starts at a sparse top layer, greedily
walks to the neighbour nearest the query, drops a layer, and repeats — logarithmic hops
instead of a linear scan. It is *approximate*: the greedy walk can end in a local
optimum.

**C3. What is the cost of that approximation here?**
Measured, not assumed: **0.4 pp** at Recall@50 (89.0 % HNSW on CPU vs 89.4 % exact on a
T4), with exact search uniformly and slightly higher — the direction and magnitude an
approximate index should lose by.

**C4. What is the candidate pool, and why is 50 the default?**
Stage 1 returns 50 candidates; stage 2 can only reorder them. So Recall@50 bounds anything
downstream. 50 is the default because **every published number here was measured at 50**,
and the default is what protects them. The pool is now a request parameter capped at 200,
where the ceiling curve flattens.

**C5. What does the ceiling curve say?**
R@1 30.6, R@50 89.4, R@100 96.0, R@200 98.7, R@1000 99.8. Widening 50→100 buys **+6.6 pp**
of reachable ceiling; 200→500 buys 0.9. Past 200 you pay latency for nothing.

**C6. Why is that measurement unusually trustworthy?**
It was taken twice by different algorithms on different hardware and agreed within 0.4 pp,
then repeated a third time on a different Colab VM and produced **bit-for-bit identical**
output — all 5 000 per-query ranks equal.

**C7. Cosine or Euclidean?**
Cosine, because CLIP is trained with a cosine objective and all embeddings are
L2-normalised. On normalised vectors the two induce the same ranking anyway
(`‖a−b‖² = 2 − 2·cos`), so the choice is about matching the training objective, not about
changing the order.

---

## D. Stage 2, and the result that went the other way

**D1. What does stage 2 do?**
It depends which build you are looking at, and the honest answer names both. On the
laptop it re-scores stage 1's candidates with exact cosine in the same ViT-B/32 space,
correcting near-ties the approximate index ordered wrongly. In the Docker image it runs
ViT-L/14 over its own 768-D collection, which is a real reranker. `LOAD_RERANK_MODEL`
decides, `backend/.env` sets it `False` and the `Dockerfile` sets it `True`, and
`/api/stats` reports the model that is loaded rather than the one configured.

**D2. Does it change anything?**
Almost never, and that is measured: 1 reordered top-10 in 5 000 caption queries, **0 in
318 phrase queries**, 0 in the deployed-container capture. The UI prints the count per
search.

**D3. Then why keep it?**
It costs 0.3 ms against ~50 ms; it becomes load-bearing as the index grows and HNSW's
approximation starts costing recall; and it is the seam a real reranker plugs into.

**D4. What would a real reranker be, and did you build it?**
Scoring in a stronger space — ViT-L/14 with its own 768-D image index. It was built on
2026-09-07, on this laptop's CPU rather than the GPU session that never happened: 5 000
vectors, 2 h 20 min at 1.55 s/image. Its acceptance rule was pre-registered in `ab4c677`
before the collection existed and was not renegotiated afterwards.

**D5. What did it measure, and did the rule take it?**
It took it. Primary endpoint, phrase-set P@10 over `single` + `pair`: 29.90 % → **31.49 %**,
paired **+1.58 pp, CI [+0.43, +2.77]** — entirely above zero. Secondaries: caption R@1
30.4 → **35.3 %**, R@10 65.9 → **70.5 %**, neither CI below zero. R@50 unmoved at 89.0 %,
which is the check that a reranker only reorders its own pool rather than reaching outside
it. It reorders 5000/5000 caption and 318/318 phrase queries, against exact cosine's 1
and 0.

**D5a. So why is it off on the laptop?**
Because the rule weighed accuracy and the cost is a separate question. It adds **+155 ms
of ViT-L/14 text encoding to every query** against ViT-B/32's 59.9 ms, 1.9 GB resident and
a 4.8 GB peak while loading. Adopting a result and shipping it are two decisions; this is
the second one, made on cost, and recorded rather than hidden.

**D5b. Careful with its latency figure.**
`evaluate_retrieval --rerank vit-l14` reports 0.2 ms per query. That is the dot product
only — the script encodes all 5 000 queries once, up front, and the product cannot. A
latency number from a benchmark is a claim about the benchmark until you check what it
amortised.

**D5c. What did it not fix?**
The pair stratum. Its CI spans zero there, so `dog and couch` is no better with a larger
encoder. A bigger tower of the same shape does not fix composition — that needs a model
that does not squash the whole query into one vector.

**D6. How much headroom is there in principle?**
At the current pool, 89.4 % of correct answers are inside the candidate set while R@1 is
30.6 % — about **59 points** of R@1 headroom, rising to ~68 at a 200-candidate pool. The
ViT-L/14 arm converted about 5 of those points.

**D7. Why not a true cross-encoder that reads image and text together?**
Because it must score every candidate at query time — 50 forward passes of a large model
per search, on a CPU. That is the correct architecture for quality and the wrong one for
this deployment; the two-tower design is what makes the index precomputable.

---

## E. Evaluation methodology

**E1. What are Recall@K, P@K and MRR, and when is each right?**
Recall@K: is the one correct answer in the top K — valid only when relevance is
single-valued (the caption benchmark). P@K: what fraction of the top K are relevant —
right when relevance is set-valued (the phrase benchmark). MRR: mean of 1/rank of the
first correct hit; rewards getting the answer near the top rather than merely present.

**E2. Why is recall not reported on the phrase benchmark?**
Because relevance there is set-valued: the median COCO category covers 127 of 5 000
images, so Recall@10 is capped at **7.9 %** even for a perfect ranker. The metric would
read as catastrophic failure while describing perfect behaviour.

**E3. Why are the strata never pooled?**
Relevant-set sizes span 8 to 2 693. A pooled mean would track query difficulty rather than
ranking quality, and would let a change in query mix look like a change in performance.

**E4. Why does every image-search number come with a random control?**
Because 72.2 % P@10 on its own could mean the corpus is homogeneous. At 3.9 % random over
the same queries, plainly it is not. The ratio, 18.3×, is the actual result.

**E5. What is the parity check?**
50 benchmark queries are also run through the real `RetrievalEngine` and the top 10 must
match the evaluator's. 50/50. Without it the benchmark could be measuring a copy of the
pipeline that has quietly diverged from the product.

**E6. What does "pre-registered" mean, concretely?**
The protocol file — sample size, strata, metric, and the accept/reject rule — is committed
**before** the harness that produces the number exists. `PART1_PROTOCOL.md` and
`HEATMAP_PROTOCOL.md` are both committed ahead of their results, and the heatmap sample
was split into a tuning half and a reporting half so no threshold was fitted on the
reported data.

**E7. Why not just re-run until a number improves?**
That is exactly what pre-registration prevents. The heatmap protocol permitted a fourth
arm only if no arm passed; arm 2 passed, so the fourth was never built. The Grad-CAM arm
lost and was written up as a loss.

**E8. Why report confidence intervals?**
Because the difference between two arms measured on the same sample is a paired quantity
with noise. +0.8 pp with a CI of [−3.5, +5.2] is not a small win; it is **no detected
effect** — and quoting the point estimate alone would have shipped the wrong method.

**E9. Where does seed 42 matter?**
Query sampling, the caption drawn per image, and the pointing-game sample. All committed,
so any run is reproducible, and the caption benchmark reproduces its previous numbers to
within a 0.1 pp drift gate.

---

## F. Engineering and product decisions

**F1. Why is the search score not shown as a percentage?**
Because it never was one. Cross-modal cosine spans ~0.23–0.35 on this index, so
`score*100` printed nearly the same number on every card and gave a meaningless query
~24 %. The bar is now drawn between **measured anchors** — floor = median nonsense score,
ceiling = p99 of real top-1 — with the raw cosine printed beside it.

**F2. Can the score tell a good query from a nonsense one?**
No, and the interface no longer implies it can. The weakest real phrase (p01 0.2697)
scores below the strongest nonsense query (p99 0.2924). The distributions overlap.

**F3. Why do uploads never enter the index?**
An earlier version indexed every uploaded image, which means any search could silently
grow the benchmark corpus and invalidate every published number. `purge_stray_entries.py`
exists to clean up after that bug.

**F4. Why does `/api/stats` report the loaded model rather than the configured one?**
Because a config value is a plan and a loaded model is a fact. `CLIP_RERANK_MODEL` says
"ViT-L/14" even when nothing was loaded; the endpoint reads the reranker's own mode.

**F5. Why serve the frontend from FastAPI in production?**
One process, one port, no CORS surface, one artifact to deploy. In development Vite proxies
`/api` and `/media`, which is why `test_serving.py` exists — those routes are free in dev
and have to be built in production.

**F6. Why rate-limit at all on a coursework project?**
Because the heatmap endpoint runs a backward pass — it is the expensive path, and an open
deployment without a limiter is a free GPU-less DoS. It is a token bucket, 30/min with
burst 10 on heavy endpoints, and it was verified by deliberately breaking it: 13 requests
through, then 429.

**F7. Why is `X-Forwarded-For` read from the right?**
Each proxy appends, so the leftmost value is whatever the caller typed. Trusting it would
hand every request a fresh bucket and silently disable the limiter. It is only consulted
when `TRUST_FORWARDED_FOR` is set, because with no proxy in front it is pure user input.

**F8. Why is the heatmap cached, and why is the renderer's version in the key?**
Caching, because a backward pass is ~350 ms. The version, because none of the other key
inputs move when the *drawing* changes — after the geometry fix, every previously cached
overlay would have gone on being served with the bug in it.

**F9. Why is the index not in the repository?**
94 MB. It is the biggest remaining gap and is documented as such: a fresh clone starts
empty, and `RUN_ME.bat` detects that and refuses to start with instructions rather than
failing into a broken state.

**F10. Why Colab?**
No local GPU. Indexing 5 000 images on a CPU is hours; on a T4 it is minutes. The
notebooks are the reproducible record of how the shipped index was built, and the ceiling
notebook is deterministic across VMs.

---

## G. The uncomfortable questions

**G1. Did you train the model?**
No. CLIP is used zero-shot; there is no training loop in the repository, and the technical
reference states that in writing. What was built is the index, the pipeline, the
explainability, the benchmarks and the deployment — and, most of the substance, the
measurement discipline around them.

**G2. Then where are the loss curves?**
There are none, because nothing was trained. What exists instead is the evaluation
evidence: the recall-vs-pool ceiling curve, per-stratum precision, the pointing game with
its controls, and the score distributions. If a fine-tune is wanted, the protocol is
written: LoRA or a linear head on COCO `train2017` (disjoint from the indexed val2017),
InfoNCE, train and held-out loss per step, and an acceptance rule on phrase-set P@10 fixed
before running.

**G3. Would fine-tuning on this dataset even help?**
Unknown, and that is the honest answer — but the risk is specific: the index is val2017,
so training on those images would contaminate every benchmark here. The clean design
trains on `train2017` and keeps val2017 as the held-out corpus.

**G4. Was AI used to write this code?**
Yes, as a drafting and learning tool, alongside documentation and papers — and no
third-party project's code was copied in. What makes the work defensible is not the
typing: it is that the protocols were committed before the runs, every hit rate is quoted
with its control, the negative results were kept rather than deleted, and every number can
be re-derived by running a named command in front of you.

**G5. What is the weakest part of this project?**
Three things, in order. Two-term queries at P@10 15.1 %. The index not shipping with the
clone. And the absence of a live deployment — the Dockerfile, the checklist and the smoke
gate exist and the container is verified locally, but the public Space does not exist.

**G6. What would you do next, and why that?**
Build the ViT-L/14 index so stage 2 becomes a real reranker — the measurement says the
headroom is ~59 points of R@1, the acceptance rule is already pre-registered, and it is the
only change here whose expected value has been quantified in advance.
