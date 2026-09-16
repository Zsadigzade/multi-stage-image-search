# Hugging Face Space — deployment checklist

> **Closed, 2026-09-16.** This route was never taken and now cannot be: free
> Hugging Face Docker Spaces stopped being available on 2026-09-15 (the account
> creation path answers 402). The permanent demo is a static build served by
> GitHub Pages instead, with the models running in the visitor's browser — see
> the "Live demo" section of the README. The workflow this checklist describes,
> `.github/workflows/deploy-hf.yml`, was deleted in the same commit as this note;
> it had never executed a line past its gate. The document is kept because it
> records why the deployment target changed, and its step 7 is still the rule
> that decides when a deployment may be called working.

**Status: nothing here has ever run.** No Hugging Face account exists as of
2026-08-25, `.github/workflows/deploy-hf.yml` has never executed a single line
past its gate, and no Space has ever been created. This is a checklist and a
code review, not a deployment record. Do not cite it as evidence the deployment
works. The only thing that will ever be evidence of that is
`scripts/smoke_deploy.py` exiting 0 against a live Space URL — see step 7.

What *is* proved is the artifact itself: the same image runs locally and passes
the smoke test, recorded in [smoke-2026-08-25.md](smoke-2026-08-25.md).

---

## 1. Preconditions

- [ ] A Hugging Face account.
- [ ] `git-lfs` installed locally (`git lfs version`).
- [ ] Write access to this GitHub repo's Settings (to add a secret and a variable).
- [ ] The local `data/chroma_db/` + `data/thumbnails/` pair intact — 5 000 ids,
      5 000 files. `python scripts/verify_data_cleanup.py` prints both counts and
      cross-checks them in each direction.

## 2. Create the Space

- [ ] New Space, **SDK: Docker**, template **Blank**. Not Gradio, not Streamlit —
      the repo ships its own Dockerfile and any other SDK ignores it.
- [ ] Hardware: the free CPU tier is the design target. The image is 3.43 GB and
      the container holds ViT-B/32 in RAM; check the tier's current RAM and
      storage limits at creation time rather than trusting a number written here.
- [ ] Visibility: public. A private Space needs a token on every request, which
      defeats the point of a demo link.
- [ ] Note the Space id (`<user>/<space-name>`) and the app URL, which is
      `https://<user>-<space-name>.hf.space` — note the **dash**, not a slash.

## 3. Push the index by hand, once

CI deliberately never touches `data/`. The workflow rsyncs with
`--exclude 'data/'` precisely so that a code deploy can never blank the index.
That means the index gets there exactly once, manually, and never again unless
you repeat this step.

```bash
git clone https://huggingface.co/spaces/<user>/<space-name> space
cd space

git lfs install
git lfs track "*.sqlite3"
git lfs track "*.bin"
git lfs track "data/thumbnails/**"
git add .gitattributes

mkdir -p data
cp -r /path/to/ISP/data/chroma_db  data/
cp -r /path/to/ISP/data/thumbnails data/

git add data .gitattributes
git commit -m "Add the 5000-image index"
git push
```

- [ ] `.gitattributes` is committed **in the same push**. The deploy workflow
      refuses to push a tree without it, because rsync `--delete` would otherwise
      remove it and every subsequent commit would store the index as ~130-byte
      pointer text — see step 8.
- [ ] After pushing, confirm on the Space's Files tab that `chroma.sqlite3` shows
      as an LFS file with a real size (~15 MB), not as a 3-line text file.

## 4. Configure GitHub

- [ ] Secret `HF_TOKEN` — a Hugging Face **write** token. Settings → Secrets and
      variables → Actions → Secrets.
- [ ] Variable `HF_SPACE` — the Space id, e.g. `your-name/multi-stage-image-search`.
      The **Variables** tab, not Secrets; the workflow reads `vars.HF_SPACE`.

Until both exist the workflow prints `not configured` and succeeds, which keeps
CI green and is why its silence today means nothing.

## 5. Deploy

The workflow triggers on a successful CI run on `main`, or manually via
`workflow_dispatch`. Prefer the manual run for the first deploy so you are
watching when it happens.

- [ ] Watch the Actions log for `Pushed. Build log: ...` and follow that link.
- [ ] Watch the Space build to completion. A Docker Space build of this image is
      slow — it installs the CPU torch stack and bakes the CLIP weights.

## 6. Environment on the Space

The Dockerfile's own defaults apply (compose overrides them locally, and those
overrides do **not** reach the Space):

| Variable | Dockerfile value | Note |
|---|---|---|
| `PORT` | 7860 | must match `app_port` in the README front matter CI adds |
| `TRUST_FORWARDED_FOR` | `True` | Spaces terminates TLS in front of the container |
| `CORS_ORIGINS` | `[]` | the SPA is served from the same origin |
| `LOAD_RERANK_MODEL` | `False` | stage 2 is a correctness pass; see the report |

**`TRUSTED_PROXY_HOPS=1` is a guess.** It defaults to 1 in
`backend/config.py:68` and nobody has ever measured how many proxies Hugging
Face puts in front of a Space. The limiter reads `X-Forwarded-For` from the
right by that many hops. If the guess is wrong the header position read is a
proxy's address rather than the visitor's, and **every visitor is rate-limited as
if they were one client** — the demo appears to break for everyone at once under
any real traffic.

- [ ] Symptom to watch for: 429s appearing for a second visitor who has made
      almost no requests.
- [ ] Fix: raise `TRUSTED_PROXY_HOPS` in the Space's variables and restart. Try 2,
      then 3. There is no way to determine the right value except by observing it.

## 7. The gate — this is the only step that proves anything

```bash
python scripts/smoke_deploy.py https://<user>-<space-name>.hf.space
```

- [ ] Exit code 0.
- [ ] `index size 5000` in the output. **If this line says 0, stop.** The build
      succeeded and the index did not arrive — see step 8.
- [ ] `heatmaps differ by query` in the output. A build can serve plausible
      overlays that ignore the query entirely; this project shipped exactly that
      for months. Standing rule 2.

Nothing short of this is a claim that the deployment works. "The build went
green" and "the search works" are different statements (standing rule 4).

The Space sleeps when idle and cold-starts on the next visitor, so the first
request after a quiet period is slow. `smoke_deploy.py` waits for health before
asserting anything.

## 8. The silent failure this is all guarding against

If git-lfs does not smudge the index into the build context — a missing
`.gitattributes`, a checkout that skipped lfs, an lfs quota problem — then
`chroma.sqlite3` is about 130 bytes of pointer text and every thumbnail is the
same. ChromaDB opens it without complaint. The container starts. The healthcheck
passes. The Space goes green and serves an empty index to every visitor, and
there is no error anywhere to notice.

Three defences now exist, at increasing distance from the failure:

1. **Build-time, in the Dockerfile.** A `RUN` step after the data `COPY` fails
   the build if `chroma.sqlite3` is under 1 MB or fewer than 1 000 thumbnails
   arrived. Verified 2026-08-25 against both a real context (`index check:
   2097152 bytes of sqlite, 1500 thumbnails`, exit 0) and a fabricated
   pointer-file context (`FATAL: ... is 77 bytes`, exit 1). Thresholds sit far
   below the real sizes so growing the corpus never trips them.
2. **Push-time, in the workflow.** `deploy-hf.yml` refuses to push a Space tree
   with no `.gitattributes`, which is the most likely cause.
3. **Run-time, step 7 above.** `index size 5000`.

**Whether Hugging Face smudges LFS before running `docker build` at all is
itself unverified.** It is the assumption the whole deployment shape rests on and
it has never been tested. Defence 1 turns that unknown from a silent
empty-index Space into a build that fails with a readable message.

## 9. Review of `deploy-hf.yml` — read as unverified code

It has never executed. What follows is a reading, not a test result.

**Sound:**

- Gated on CI concluding `success`, so a red commit cannot reach a public URL.
- Checks out `workflow_run.head_sha`, i.e. the commit CI actually verified, not
  wherever `main` drifted to.
- `GIT_LFS_SKIP_SMUDGE=1` on the clone — it preserves the index without
  downloading it, which is correct and saves the whole transfer.
- `rsync --delete` excluding `data/` and `.gitattributes`, with a hard refusal to
  push if `.gitattributes` went missing anyway. The reasoning in its comments is
  right and the belt-and-braces check is the correct shape.
- README front matter is generated into the Space copy rather than committed
  here, so `app_port: 7860` cannot drift out of the repo's sight.

**Unverified or worth knowing:**

- `app_port: 7860` must equal the Dockerfile's `PORT`. Both say 7860 today.
  Nothing enforces the equality; changing one silently breaks the Space.
- The whole repo is rsynced except `data/` — `tests/`, `notebooks/`, `reports/`,
  `.github/` all land in the public Space. That is not a new exposure, since the
  GitHub repo is already public, but anything ever added here becomes public
  twice.
- The Space's `README.md` is overwritten on every deploy. Do not hand-edit it in
  the Space UI; the change will vanish on the next push.
- `concurrency: cancel-in-progress: true` can cancel a deploy mid-run. `git push`
  is atomic so a half-pushed tree is not a risk, but a cancelled run leaves no
  record of what it would have pushed.
- Nothing in the workflow verifies the Space actually came up afterwards. Step 7
  is manual, and stays manual until a Space exists to point CI at.
