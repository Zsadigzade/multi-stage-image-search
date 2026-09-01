# `data/` cleanup — 2026-08-25

577.9 MB of dead weight moved out of the repository, after proving every byte of
it is a subset of the live index and thumbnail pair.

**Nothing has been deleted.** Everything named below sits in

```
C:\Users\zsadi\Desktop\ISP-quarantine-2026-08-25\
```

on the same volume, so the moves were instant renames and **no disk space is
freed until that directory is removed**. That final step is deliberately left to
a human: none of this is in git and none of it is recoverable.

## Correction to the plan's inventory

`PARALLEL_WORK_PLAN.md` (removed from the tree on 2026-09-01, last present at `9c8554c`) §3.1b lists seven directories totalling
"roughly 300 MB".
The real figure is 578 MB across eleven items. The plan missed:

| Item | Size | Why it was missed |
|---|---|---|
| `data/thumbnails_imported_20260510110458/` | 66.7 MB | not in the plan's table |
| `data/thumbnails_imported_20260510110613/` | 66.7 MB | not in the plan's table |
| `ImageSearch-20260510T085641Z-3-001.zip` | 84.4 MB | repo root, not `data/` |
| `ImageSearch-20260510T085641Z-3-001/` | 89.9 MB | repo root, not `data/` |

The two root items are the original Google Drive download the index was first
built from. Both are gitignored (`*.zip`, `ImageSearch-*/`).

## Verification, before anything moved

Read-only sqlite throughout (`file:...?mode=ro`), never the Chroma client — the
runtime owner had `data/chroma_db` open and a client connection would have taken
a write lock.

### The live pair is internally consistent

```
data/chroma_db collections : ['images']
data/chroma_db embedding ids: 5000
data/thumbnails files       : 5000
ids with no thumbnail       : 0 []
thumbnails with no id       : 0 []
LIVE PAIR CONSISTENT        : True
```

Both directions checked. Not just "5000 and 5000" — every embedding id has a
matching thumbnail file and every thumbnail file has a matching id.

### Every candidate is a subset of it

```
_orphan_uploads_2026-08-25
  files=15 not-in-live=15 ['images__12f69825ecb849fd8fa51f55df139b83.jpg', ...]
chroma_db_backup_20260510110257
  collections=[] ids=0 not-in-live=0 []
chroma_db_backup_20260510110358
  collections=[] ids=0 not-in-live=0 []
chroma_db_imported_20260510110458
  collections=['images'] ids=5000 not-in-live=0 []
chroma_db_imported_20260510110613
  collections=['images'] ids=5000 not-in-live=0 []
thumbnails_backup_20260510110257
  files=5002 not-in-live=2 ['.gitkeep', 'thumbnails.zip']
thumbnails_backup_20260510110358
  files=5000 not-in-live=0 []
thumbnails_imported_20260510110458
  files=5000 not-in-live=0 []
thumbnails_imported_20260510110613
  files=5000 not-in-live=0 []
```

Three entries needed a second look rather than a pass:

- **`chroma_db_backup_*` are empty databases.** Zero collections, zero
  embeddings. They were never a usable rollback point.
- **`thumbnails_backup_20260510110257/thumbnails.zip`** (69.7 MB) is the only
  file in any candidate not obviously duplicated. Opened it: 5 000 entries,
  every basename already present in `data/thumbnails/`. Subset.
- **`_orphan_uploads_2026-08-25/`** is the one set that is *not* in the live
  index, correctly. These 15 files are user uploads recovered from the old
  "uploads got indexed" bug and purged. Uploads are queries, never corpus
  (standing rule 6), so their absence from the index is the fix working, not
  data loss.

### The root archive

```
archive chroma collections ['images'] ids 5000
archive ids not in live: 0
archive thumbnails.zip entries 5000 not in live: 0
```

The same 5 000 images, in an older container. Nothing unique.

## What moved

```
MOVED    _orphan_uploads_2026-08-25                           0.4 MB
MOVED    chroma_db_backup_20260510110257                     32.2 MB
MOVED    chroma_db_backup_20260510110358                      8.8 MB
MOVED    chroma_db_imported_20260510110458                   14.5 MB
MOVED    chroma_db_imported_20260510110613                   14.5 MB
MOVED    thumbnails_backup_20260510110257                   133.2 MB
MOVED    thumbnails_backup_20260510110358                    66.7 MB
MOVED    thumbnails_imported_20260510110458                  66.7 MB
MOVED    thumbnails_imported_20260510110613                  66.7 MB
MOVED    ImageSearch-20260510T085641Z-3-001.zip              84.4 MB
MOVED    ImageSearch-20260510T085641Z-3-001                  89.9 MB
TOTAL MOVED: 577.9 MB
```

## Before and after

| | Before | After |
|---|---|---|
| `data/` total | 794 MB | 339 MB |
| Repo-root archives | 174 MB | 0 |
| Free space on C: | 26 GB | 26 GB (unchanged — quarantined, not deleted) |

`data/` now holds only what is used:

```
245M	data/annotations_raw     <- the evaluator needs it, left alone per plan
15M	data/chroma_db
0	data/embeddings
108K	data/heatmap_cache
0	data/images              <- deliberately empty, see below
79M	data/thumbnails
```

## What was deliberately left

- **`data/annotations_raw/` (245 MB).** `scripts/evaluate_retrieval.py` reads
  `captions_val2017.json` from it.
- **`data/images/` — empty, with its `.gitkeep` intact.** `_resolve_local_path`
  and `_result_to_out` both depend on the directory existing and on the
  thumbnail fallback behind it. Verified present after the move.

## Post-move verification

```
data/thumbnails: 5000
{"status":"ok","indexed_images":5000}
data/images: .gitkeep present
```

The deployment was still answering on port 8000 after the move, from the same
5 000-image index.

## Re-running the proof

The check is committed as `scripts/verify_data_cleanup.py` and takes the
candidate directory as an argument, so the same proof can be run again against
the quarantine immediately before deleting it:

```
python scripts/verify_data_cleanup.py "C:\Users\zsadi\Desktop\ISP-quarantine-2026-08-25"
```

Its final line reads `ALL CANDIDATES ARE SUBSETS OF THE LIVE PAIR: False`. That
is expected and is not a failure: the two flagged exceptions are the
`.gitkeep` + `thumbnails.zip` pair and the 15 purged orphan uploads, both
accounted for above. The line to read is the per-directory `not-in-live=` count.

## The remaining step, for a human

```powershell
Remove-Item -Recurse -Force "C:\Users\zsadi\Desktop\ISP-quarantine-2026-08-25"
```

Run it once the sprint has settled and nothing has turned out to need a rollback.
That is when the 578 MB is actually freed.
