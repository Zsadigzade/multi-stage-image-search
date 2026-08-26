# For Part 2 — `/api/stats` advertises a reranker that is not loaded

> **RESOLVED 2026-08-26.** Fixed along the shape suggested below:
> `SearchEngine.active_rerank_model_name()` returns a name only when a rerank
> encoder was constructed against a matching collection, `None` otherwise, and
> `rerank_mode()` names what stage 2 is doing. Two tests assert both states
> through `DummyEngine`. Verified over HTTP against the rebuilt container:
> `{"rerank_model": null, "rerank_mode": "exact-cosine"}`. The rest of this note
> is kept as the record of the defect.

Raised by Part 3. `backend/app.py` is Part 2's file, so this is a request, not
an edit.

## What the deployed container returns

```
$ curl -s http://localhost:8000/api/stats
{"indexed_images": 5000, "gpu_available": false, "retrieval_model": "ViT-B/32", "rerank_model": "ViT-L/14"}
```

Its own environment, from `docker inspect isp-app-1`:

```
LOAD_RERANK_MODEL=False
```

No ViT-L/14 is loaded. No `images_vitl14` collection exists —
`data/chroma_db` holds exactly one collection, `images`. The endpoint reports a
capability the process does not have.

## Where it comes from

`backend/app.py:366`:

```python
"rerank_model": settings.CLIP_RERANK_MODEL,
```

`settings.CLIP_RERANK_MODEL` is a config default (`"ViT-L/14"`,
`backend/config.py:18`) that is read unconditionally. It never consults
`settings.LOAD_RERANK_MODEL`, and never asks whether
`SearchEngine._get_rerank_collection()` found anything. Compare
`backend/search_engine.py:92-96`, which does gate on all three conditions before
constructing the encoder.

## Why it matters beyond tidiness

This is the same defect class as `top_k` being accepted, documented and silently
discarded — standing rule 5, "a parameter in the schema is not a parameter in the
behaviour". Here it is an output field rather than an input, but the failure is
identical: the API asserts something the code does not do.

It is also the vault's standing rule 1 leaking into the product surface. The
project has a written rule never to call stage 2 a reranker without a
measurement, and the deployed API calls it one, in JSON, to anyone who opens
`/api/stats`. A supervisor demo that opens that endpoint is shown a claim the
report explicitly disavows.

Corroborating measurement from the same session, in
[reports/deploy/demo-capture-2026-08-25.md](../deploy/demo-capture-2026-08-25.md):
across 8 queries and 40 results, every `retrieval_score` equals its
`rerank_score` to four decimal places. Stage 2 reordered nothing.

## Suggested shape, not a prescription

Report what is actually loaded rather than what is configured. The engine knows;
the endpoint does not ask. Something like:

```python
"rerank_model": engine.active_rerank_model_name(),   # None when nothing is loaded
```

with the accessor returning `None` unless `LOAD_RERANK_MODEL` is set, the model
was constructed, and the rerank collection exists. A `null` here is honest and
the frontend can render "single-stage" from it.

Whatever shape you pick, standing rule 5 applies to the fix as much as to the
bug: add a test that asserts the field goes `null` when the reranker is off.
`DummyEngine` in the fast suite can cover both states without loading anything.

## Interaction with Part 1

Part 1 §1.4 may build the `images_vitl14` collection, at which point a ViT-L/14
reranker really would be loaded and this field would become true by accident.
That does not retire the bug — the field would still be a config echo that
happens to agree. It also does not block you: the correct behaviour is the same
either way.
