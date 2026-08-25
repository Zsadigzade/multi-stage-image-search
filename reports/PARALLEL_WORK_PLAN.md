# Parallel Work Plan — three concurrent agent sessions

Written 2026-08-25 after a full sweep of the repo and the vault notes
(`05-Projects/ISP-image-search/HOME.md`, `.../reference/SESSION_HANDOFF.md`).

Baseline at the time of writing: `main` at `4e36c3b`, **pushed** (the vault handoff
claiming otherwise is stale). 108 tests. R@1 30.4 % / R@5 55.0 % / R@10 65.9 % / MRR 0.421
over 5 000 caption queries. Stage 2 is a correctness pass, not a reranker.

---

## 0. Shared contract — every agent reads this section first

### Working tree

All three parts run in **the same working tree**, `C:\Users\zsadi\Desktop\Sem4\ISP`.
No worktrees, no branches. Conflict safety comes entirely from file ownership and
runtime ownership, both of which are enforced below.

### File ownership

An agent edits **only** the paths its part owns. If it needs a change in a file it does
not own, it stops and reports the request rather than making the edit.

| Path | Owner |
|---|---|
| `notebooks/**` | Part 1 |
| `scripts/evaluate_retrieval.py`, `scripts/index_images.py`, `scripts/purge_stray_entries.py` | Part 1 |
| `backend/models/clip_encoder.py`, `backend/models/cross_encoder.py` | Part 1 |
| `backend/config.py` | Part 1 |
| `tests/test_cross_encoder.py`, `tests/test_clip_attention.py` | Part 1 |
| `data/**` (after the day-one window) | Part 1 |
| `reports/metrics/**` | Part 1 |
| `backend/app.py`, `backend/search_engine.py`, `backend/ratelimit.py`, `backend/pipeline.py` | Part 2 |
| `backend/models/attention_viz.py` | Part 2 |
| `frontend/**` | Part 2 |
| `tests/**` except the two Part 1 files | Part 2 |
| `pyproject.toml` | Part 2 |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.gitignore` | Part 3 |
| `.github/workflows/**` | Part 3 |
| `scripts/smoke_deploy.py`, `scripts/generate_heatmap_examples.py` | Part 3 |
| `README.md`, `README_FOR_AGENTS.md`, `NEXT_ACTIONS.md` | Part 3 |
| `reports/**` except `reports/metrics/` | Part 3 |

`.github/workflows/ci.yml` is owned by Part 3, but Part 2 needs two steps added to it
(ruff, frontend tests). Part 2 writes those steps into
`reports/handoff/ci-steps-from-part-2.yml` and Part 3 applies them. Nobody edits that
file from two sessions.

### Git

- Stage with **explicit paths only**: `git add backend/app.py frontend/src/App.jsx`.
- **Never** `git add .`, `git add -A`, `git commit -a`. The index is shared; a wildcard
  add will stage another agent's half-written file into your commit.
- Commit as you finish coherent units. Prefix the subject with nothing special — normal
  commit messages — but keep each commit inside your owned paths.
- Do not rebase, reset, stash, or force-push. If `git status` shows files you do not own
  as modified, that is another agent working, not a problem to fix.

### Runtime ownership

Only one process at a time may bind port 8000/5173, open `data/chroma_db` for writing,
or download CLIP weights.

- **Part 1 is the runtime owner.** It alone runs `start.ps1`, `uvicorn`,
  `scripts/evaluate_retrieval.py`, `pytest -m slow`, and anything that writes to
  `data/chroma_db`.
- **Part 3 gets one exception: the day-one window** (see §4). It runs the container proof
  and the `data/` cleanup *before Part 1 starts*, on port 8001 under a distinct compose
  project name. After it reports the window closed, Part 3 never runs a container again.
- **Part 2 is static.** It may run `pytest -m "not slow"` (which uses `DummyEngine` and
  `tmp_path`, never the real index), `npm run build`, and `vitest`. It may not start the
  server, run Docker, or run slow tests.
- Part 1 warms `~/.cache/clip` once at the start. Parts 2 and 3 must never trigger a CLIP
  download; two concurrent downloads of the 338 MB weights can corrupt the cache.

### Vault

Each part writes **one new file** into
`C:\Users\zsadi\Desktop\vault\First Vault\06-Inbox\pending\`, named
`inbox-2026-08-25-1NN <part title>.md`, following the existing inbox frontmatter
convention. Use `-101` for Part 1, `-102` for Part 2, `-103` for Part 3.

**No agent edits `SESSION_HANDOFF.md` or `HOME.md`.** Three concurrent writers on one
handoff note is a guaranteed conflict; the user merges via `/approve-inbox` and
`/vault-log` afterwards.

### Standing verification rules (from the vault — these have already burned this project)

1. **Never call stage 2 a reranker** unless a measurement shows it beating the baseline.
   It changed the top 10 for 1 query in 5 000 and moved no metric.
2. **Every heatmap check compares two different queries against the same image** and
   byte-diffs the output. One plausible-looking overlay is not evidence; the feature once
   ignored its query entirely for months.
3. **Benchmarks are interleaved and shuffled, never run condition-by-condition.** A tidy
   "+18.7 ms" measured sequentially was entirely drift; interleaved it was +0.5 ms.
4. **`scripts/smoke_deploy.py <url>` is the only gate for claiming a deployment works.**
   It tests over HTTP from outside the process.
5. **A parameter in the schema is not a parameter in the behaviour.** `top_k` was accepted,
   documented, and silently discarded. Assert what a documented input actually reaches.
6. **Uploads are queries, never corpus.** Nothing a user submits enters ChromaDB.
7. **Green CI does not cover explainability.** The 12 model-backed tests are excluded from
   CI. A heatmap regression will pass GitHub.

---

## 1. Part 1 — Retrieval quality and measurement

**Role: runtime owner.** This part answers the only open question the vault says is worth
answering about the pipeline, and it measures the thing the product actually does for the
first time.

### 1.1 Establish the baseline (do this first)

- Warm the CLIP weight cache, then run `python scripts/evaluate_retrieval.py --n 0`.
- Confirm R@1 30.4 % / R@5 55.0 % / R@10 65.9 % / MRR 0.421. If the numbers differ, stop
  and report — something drifted and every comparison below is void until it is explained.
- Record the run verbatim to `reports/metrics/baseline-caption-eval.md`, including the
  exact command, seed, index count, and wall-clock.

### 1.2 Build a short-query evaluation set

The existing evaluator scores **COCO captions** — full sentences. The product takes
**short phrases**. Nobody has ever measured phrase→image retrieval, so no accuracy change
can currently be shown to help a demo query.

- Add `scripts/build_query_set.py`. Source: `data/annotations_raw/annotations/` (already
  on disk, gitignored). Derive ~300 short queries — COCO category names, category pairs
  ("dog on a couch"), and short noun phrases extracted from captions.
- Ground truth must be defensible and reproducible: state the exact rule (e.g. an image is
  relevant if its instance annotations contain the category, or the query's head noun
  appears in one of its captions), fix a seed, and commit the generated query file.
- Extend `scripts/evaluate_retrieval.py` with a `--queries <file>` mode. Relevance is now
  set-valued rather than a single ground-truth image, so R@K and MRR need a defined
  variant — write down which one you used.
- Record the baseline on this new set to `reports/metrics/baseline-phrase-eval.md`.

A new benchmark that cannot be regenerated from scratch is worth nothing. The script, the
rule, and the seed all get committed.

### 1.3 Prompt templating

`encode_text()` tokenizes the raw query string. There is no `"a photo of {}"` template
and no ensemble anywhere in the repo — not in the backend, not in the evaluator, not in
the indexing notebook.

- Add templating behind a config flag in `backend/config.py`, **default off** until it is
  measured.
- Measure on both eval sets, interleaved and shuffled.
- Expect a larger effect on the phrase set than the caption set, and say so either way.
- Flip the default only if the phrase-set number improves and the caption-set number does
  not regress. Record both in `reports/metrics/prompt-template.md`.

### 1.4 Build the `images_vitl14` collection

- In Colab: **re-download COCO val2017 originals.** `data/images/` on the laptop is empty;
  only 256 px thumbnails survive. Encoding ViT-L/14 from thumbnails while ViT-B/32 was
  encoded from originals would confound the experiment permanently — a null result would
  be unreadable.
- Encode all 5 000 images with ViT-L/14, export the collection, extract it locally into
  `data/chroma_db` as `images_vitl14`.
- `SearchEngine._get_rerank_collection()` picks it up automatically; `CrossEncoderReranker`
  switches to `vit-l14` mode. Verify the mode actually switched by reading the startup log,
  not by assuming.

### 1.5 Measure the reranker — outcome pre-registered

Run both eval sets with and without the collection present, interleaved.

**Decided in advance, before the number exists:** if ViT-L/14 reranking does not beat
R@1 30.4 % / R@10 65.9 %, it is written up as a **negative result**. The collection stays
buildable, `LOAD_RERANK_MODEL` stays effectively off, and stage 2 keeps being described as
a correctness pass. Do not iterate until a number moves; do not enable it because it is
"close". Record the outcome either way in `reports/metrics/vitl14-rerank.md`, and include
the RAM and latency cost alongside whatever recall it bought.

### 1.6 Measure image→image retrieval

`search_image` / `search_image_url` have never been measured. Define a protocol — e.g.
hold out an image, query with it, check whether images sharing its COCO categories rank
highly — and report it. Say plainly if the protocol is weaker than the text one.

### 1.7 Keep the tests honest

Update `tests/test_cross_encoder.py` for whichever mode the reranker ends in, and
`tests/test_clip_attention.py` if `clip_encoder.py` changed. Run `pytest -m slow` locally —
CI will not run it.

### Done when

- Four files exist under `reports/metrics/` with commands, seeds and verbatim output.
- Every claim in them traces to a run in this session.
- `pytest` (full, including slow) is green.
- One inbox note written to the vault.

---

## 2. Part 2 — Backend and frontend engineering

**Static only.** No server, no Docker, no slow tests, no CLIP downloads.

### 2.1 `GET /api/similar/{image_id}`

`handleSimilarSearch` in `frontend/src/App.jsx` currently downloads the full image into the
browser, wraps it in a `File`, and re-uploads it to `/api/search/image` — a full round
trip to answer a question the server can answer from its own index. Add an endpoint that
fetches the stored embedding by id, queries Chroma, drops the query image from its own
results, and returns the standard `SearchResponseOut`. Honour `top_k` the same way the
other three modes do, and add a test that proves it is honoured (see standing rule 5).

### 2.2 `search_engine.py` cleanup

- `_rerank_text` and `_rerank_image` are near-identical; collapse the shared tail.
- `metas[ids.index(r["id"])]` inside a list comprehension is O(n²) over the candidate
  pool. Build one `dict(zip(ids, metas))` and index it.
- `score_map` is assigned and never read, in both methods.
- `import time` is repeated inside four method bodies; hoist it.
- `get_heatmap()` runs a full `os.listdir()` of the cache directory on every request just
  to check eviction. Only sweep every N writes.
- Behaviour must not change. Nothing here is a bug fix; if a test starts failing, the
  cleanup is wrong.

### 2.3 Lint and type config — config now, format later

- Add `ruff` to `pyproject.toml` with a config the repo can actually satisfy, and write
  the CI step into `reports/handoff/ci-steps-from-part-2.yml` for Part 3 to apply.
- Fix ruff findings **only in Part 2's owned files.**
- **Do not run a repo-wide `ruff format`.** It would rewrite files owned by Parts 1 and 3
  and turn a formatting diff into a merge problem. The whole-repo pass happens once, solo,
  after all three parts land (§4).

### 2.4 `/api/metrics` is close to useless

It reports a mean over the last 200 samples. Report p50 and p95, keep the count, and split
retrieval from rerank from heatmap. A mean latency hides exactly the tail the report needs
to discuss.

### 2.5 Frontend demo polish

Scope is demo clarity, not a redesign.

- Loading skeleton, empty state, and a real error state — an axios failure currently has
  no dedicated presentation.
- Surface what the API already returns and the UI throws away: `retrieval_ms`,
  `rerank_ms`, `total_candidates`. The whole point of the project is the staged pipeline;
  the UI should show it.
- `HeatmapModal` shows an overlay with no explanation. Add a caption: Grad-CAM at 75 % of
  ViT depth, conditioned on the text query, 7×7 patch grid upscaled — that is the feature
  being demonstrated and it currently demonstrates itself silently.
- The image-URL detector in `handleTextSearch` is
  `/https?:\/\/.+\.(jpg|jpeg|png|webp|bmp|gif)(\?.*)?$/i` — it hijacks any pasted URL that
  happens to end in an image extension and silently switches search mode with no feedback.
  Make the mode switch visible, or gate it.

### 2.6 Frontend tests

There are none. Add `vitest` + `@testing-library/react`. Cover at minimum: the TanStack
query-key composition (including `topK`, which is what makes the picker work), the
URL-detection regex above, and the heatmap modal's request shape. Write the CI step into
the handoff file for Part 3.

### Done when

- `pytest -m "not slow"` green, `npm run build` green, `vitest` green.
- `ruff check` clean on Part 2's owned paths.
- `reports/handoff/ci-steps-from-part-2.yml` exists.
- One inbox note written to the vault.

---

## 3. Part 3 — Deploy proof, cleanup, docs, report

### 3.1 THE DAY-ONE WINDOW — do these two things first, before Part 1 starts

Both touch `data/`, and Part 1 will be writing there for the rest of the sprint. Announce
when the window opens and when it closes.

**a) Prove the deploy against today's index.**

```powershell
docker compose -p isp-proof up --build -d          # host port 8001, not 8000
python scripts/smoke_deploy.py http://localhost:8001
docker compose -p isp-proof down
```

`docker-compose.yml` currently maps 8000; use an override or `-p` plus an explicit port
mapping so nothing collides with the runtime owner. Capture the smoke output **verbatim**
into `reports/deploy/smoke-2026-08-25.md`, including the index count, the two-query
heatmap byte-diff result, the 429 from the limiter, and the `top_k` ceiling refusal. This
is the green baseline every later change is measured against.

**b) Delete the stale `data/` copies — verify first.**

`data/` holds roughly 300 MB of dead weight, all gitignored, none of it in git:

| Directory | Size |
|---|---|
| `data/thumbnails_backup_20260510110257/` | 146 M (5 001 files) |
| `data/thumbnails_backup_20260510110358/` | 79 M |
| `data/chroma_db_backup_20260510110257/` | 33 M |
| `data/chroma_db_imported_20260510110458/` | 15 M |
| `data/chroma_db_imported_20260510110613/` | 15 M |
| `data/chroma_db_backup_20260510110358/` | 8.8 M |
| `data/_orphan_uploads_2026-08-25/` | 456 K (15 files) |

Before deleting anything: prove `data/chroma_db` holds exactly 5 000 entries, that
`data/thumbnails/` holds 5 000 files whose names match those entries, and that no backup
directory contains an id or file the live pair lacks. **This is irreversible — none of it
is recoverable from git.** Report exactly what was removed and how much was freed. Leave
`data/annotations_raw/` (245 M) alone; the evaluator needs it. Leave the empty
`data/images/` in place; `_resolve_local_path` and `_result_to_out` both depend on the
thumbnail fallback path and on that directory being mountable.

Then close the window and hand the runtime to Part 1.

### 3.2 Hugging Face Space — checklist, not a deployment

There is still no HF account, so `deploy-hf.yml` is inert by design (no `HF_TOKEN`, no
`HF_SPACE`, workflow reports "not configured" and succeeds).

- Review `deploy-hf.yml` for correctness on the assumption it will one day run. It has
  never executed; read it as unverified code.
- Write `reports/deploy/HF_SPACE_CHECKLIST.md`: exact steps to create the Space, the
  one-time manual `git lfs` push of `data/chroma_db` (15 M) plus `data/thumbnails`
  (79 M) which CI deliberately never touches, the secret and variable names, and the
  `TRUSTED_PROXY_HOPS=1` caveat — it is a **guess** at how many proxies HF puts in front
  of a Space, and if the live limiter throttles every visitor as one client, that is the
  setting to raise.
- Do not claim the deployment works. Nothing has run against a Space.

### 3.3 Documentation debt

- `NEXT_ACTIONS.md` is a stale plan from 2026-03-30 with a disclaimer bolted on top. Its
  content is wrong in several places (Action 3 describes full-res images that never
  existed). Retire it or rewrite it against reality.
- `README_FOR_AGENTS.md` has duplicated bullets (`backend/app.py` and
  `attention_viz.py` are each listed twice, two items numbered 2 in the task list) and
  still says `data/images/` is populated and full-resolution is used by default. It is
  empty. Fix.
- `test_backend_fixes.py` sits at the repo root outside `tests/`, is not collected by
  pytest (`testpaths = ["tests"]`), and is referenced by `README_FOR_AGENTS.md` as a way
  to run tests. Verify whether anything in it is still live; fold it into `tests/` or
  delete it.
- The stray remote branch `imgbot` on origin — check what it is and whether it should
  survive. Do not delete a remote branch without asking.

### 3.4 The supervisor report

Write `reports/SUPERVISOR_REPORT_STAGE2.md`. Everything that does not depend on Parts 1
and 2 gets written now; measured numbers get explicit placeholders.

- Architecture and the three stages, with an honest account of what stage 2 is.
- Method: how retrieval accuracy is measured, why matching the published CLIP ViT-B/32
  COCO 5k baseline within a point is the actual evidence the pipeline is wired correctly
  (a subtly broken pipeline lands far below its baseline, not slightly off it).
- Deploy evidence from §3.1a.
- Explainability: what Grad-CAM at 75 % depth shows, why the last block returns zeros,
  and why the query-conditional check is a byte-diff of two queries rather than a look.
- Limitations, stated plainly: 5 000 images not 118 k; scaling to train2017 breaks the
  bake-the-index-into-the-container deploy shape and is mutually exclusive with the
  free-tier plan until one of them is redesigned; CI cannot catch an explainability
  regression; no live deployment exists.
- Demo script: the exact queries to type, in order, and what each one demonstrates.
- An architecture diagram.

Every number that Part 1 or Part 2 will produce goes in as a literal marker:
`<<TBD-P1: phrase-set R@1>>`. Do not write a plausible number as a placeholder — a
placeholder that looks like a result will survive into the final document.

### Done when

- `reports/deploy/smoke-2026-08-25.md` holds verbatim smoke output.
- `data/` cleanup reported, with before/after sizes.
- `HF_SPACE_CHECKLIST.md` written.
- The report is complete apart from `<<TBD-...>>` markers, and every marker is listed in a
  table at the end of the report so the fill-in pass cannot miss one.
- One inbox note written to the vault.

---

## 4. Sequencing and the final solo pass

```
  Part 3 day-one window  ──►  deploy proof + data/ cleanup, port 8001, ~1h
           │
           ▼
  ┌────────┴────────┬─────────────────┐
  Part 1            Part 2            Part 3 (docs/report, static)
  runtime owner     static only       no further runtime
  └────────┬────────┴─────────────────┘
           ▼
  Final solo pass (you)
```

The final pass is not delegated:

1. Repo-wide `ruff format` + `ruff check --fix`, in one commit that contains nothing else.
2. Fill every `<<TBD-...>>` in the supervisor report from `reports/metrics/`.
3. Full `pytest` including `-m slow`, on the final index.
4. Rebuild the container on the final index and run `scripts/smoke_deploy.py` again —
   §3.1a proved yesterday's index, not this one.
5. `/approve-inbox`, then `/vault-log`, so `SESSION_HANDOFF.md` and `HOME.md` are rewritten
   once by a single writer.

## 5. What is deliberately out of scope

- Scaling to train2017 (118 k). It breaks the deployment shape, not just the latency, and
  the vault treats "scale the corpus" and "keep this deployment" as mutually exclusive
  until one is redesigned.
- A frontend visual redesign. Demo clarity only.
- Actually creating the HF Space. No account exists.
- ViT-B/16 for finer heatmaps. It would explain a model that did not produce the ranking.
