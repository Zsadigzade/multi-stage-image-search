"""Measures how accurate text search is on the local index. Two benchmarks.

Caption mode is the default and follows notebooks/02_evaluate_pipeline.ipynb: take
one COCO caption per indexed image, search with it, and see where that image ends
up. There is exactly one right answer, so Recall@K and MRR make sense here. The
point is to land near the published zero-shot CLIP ViT-B/32 COCO numbers, which is
how I know the indexing and the querying are wired up correctly.

Phrase mode (--queries) uses the short queries a real user types, scored against
the relevant sets built by scripts/build_query_set.py. Recall is not reported
there: the median relevant set is over 100 images out of 5000, so even a perfect
ranker could only reach about 8% recall@10. P@10 and hit@1 are printed per group
and the groups are never averaged together.

Both modes also show what stage 2 changes, by scoring the same candidates again
with exact cosine. That is a correctness check, not a stronger model.

No GPU needed. Only the text encoder runs, the images are already indexed.

    python scripts/evaluate_retrieval.py                     # 1000 captions
    python scripts/evaluate_retrieval.py --n 0               # every indexed image
    python scripts/evaluate_retrieval.py --queries eval/phrase_queries_v1.json
    python scripts/evaluate_retrieval.py --template ensemble --save-scores run.json
    python scripts/evaluate_retrieval.py --parity 50         # evaluator vs SearchEngine

--save-scores writes the per-query numbers so scripts/compare_runs.py can compare
two runs properly. Comparing two averages is not enough, because the noise on
caption R@1 at 5000 queries is already about 0.65 points.

Caption mode needs data/annotations_raw/annotations/captions_val2017.json, from
http://images.cocodataset.org/annotations/annotations_trainval2017.zip
"""

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from functools import partial

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import chromadb
import clip
import numpy as np
import torch
from config import settings
from models.clip_encoder import TEMPLATE_MODES, prompt_variants

CAPTIONS_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "annotations_raw",
    "annotations",
    "captions_val2017.json",
)
CANDIDATE_POOL = 50  # matches RETRIEVAL_TOP_K; also bounds MRR
BASE_TOP_K_LIST = [1, 5, 10, 50]  # the Ks every published number in reports/ was read at
TOP_K_LIST = BASE_TOP_K_LIST  # default pool is 50, so the last K is already the ceiling
PRECISION_K_LIST = [5, 10]


def recall_ks(pool: int) -> list[int]:
    """Which recall@K to report for a given candidate pool.

    recall@pool is the ceiling on anything stage 2 can reach, so the run has to
    actually compute it -- printing "recall@200 is the pool ceiling" while only
    ever measuring recall@50 states a number that was never taken. 50 is kept
    whenever it fits so a widened sweep stays comparable to the baseline, and no K
    above the pool is reported, because recall@50 over 5 candidates is recall@5.
    """
    return sorted({k for k in BASE_TOP_K_LIST if k <= pool} | {pool})


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def load_caption_pairs(indexed_ids: set[str], n: int, seed: int) -> list[dict]:
    """One randomly chosen caption per indexed image."""
    with open(CAPTIONS_PATH, encoding="utf-8") as f:
        coco = json.load(f)

    captions_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        captions_by_image[ann["image_id"]].append(ann["caption"])

    stem_by_image = {img["id"]: os.path.splitext(img["file_name"])[0] for img in coco["images"]}

    rng = random.Random(seed)
    queries = []
    for image_id, captions in captions_by_image.items():
        stem = stem_by_image.get(image_id)
        if stem in indexed_ids:
            queries.append(
                {
                    "id": stem,
                    "text": rng.choice(captions),
                    "stratum": "caption",
                    "relevant": {stem},
                }
            )

    rng.shuffle(queries)
    return queries if n <= 0 else queries[:n]


def load_phrase_queries(path: str, index_hash: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)

    if payload.get("index_sha256") != index_hash:
        raise SystemExit(
            f"{path} was built against a different index\n"
            f"  file:  {payload.get('index_sha256', '?')[:16]}\n"
            f"  local: {index_hash[:16]}\n"
            "regenerate it with scripts/build_query_set.py"
        )

    return [
        {
            "id": q["id"],
            "text": q["text"],
            "stratum": q["stratum"],
            "relevant": set(q["relevant"]),
        }
        for q in payload["queries"]
    ]


# ----------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------


def encode_queries(model, device, texts, template, batch_size=256):
    """Encode all the queries once, in batches.

    In a templating mode each query becomes several sentences and the vectors are
    averaged, exactly like CLIPEncoder.encode_text does, so a result measured here
    describes what the real server would encode.
    """
    variants_per_query = [prompt_variants(t, template) for t in texts]
    width = len(variants_per_query[0])
    flat = [v for variants in variants_per_query for v in variants]

    out = []
    for i in range(0, len(flat), batch_size):
        tokens = clip.tokenize(flat[i : i + batch_size], truncate=True).to(device)
        with torch.no_grad():
            features = model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        out.append(features.cpu().float().numpy())
        print(f"  encoded {min(i + batch_size, len(flat))}/{len(flat)}", end="\r")
    print()

    embeddings = np.concatenate(out, axis=0).reshape(len(texts), width, -1)
    embeddings = embeddings.mean(axis=1)
    return embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------


def score_single_truth(ranked: list[str], relevant: set[str], ks: list[int] | None = None) -> dict:
    """Caption mode: exactly one relevant image, so recall and MRR apply."""
    truth = next(iter(relevant))
    result = {f"recall@{k}": float(truth in ranked[:k]) for k in (ks or TOP_K_LIST)}
    result["mrr"] = 1.0 / (ranked.index(truth) + 1) if truth in ranked else 0.0
    return result


def score_set_truth(ranked: list[str], relevant: set[str]) -> dict:
    """Phrase mode: many images are relevant, so use precision and not recall.

    With a median of 127 relevant images, recall@10 cannot go above 7.9% even for
    a perfect ranker, so it would look like a failure. See PART1_PROTOCOL.md.
    """
    result = {f"p@{k}": sum(1 for r in ranked[:k] if r in relevant) / k for k in PRECISION_K_LIST}
    result["hit@1"] = float(bool(ranked) and ranked[0] in relevant)
    return result


def summarise(rows: list[dict]) -> dict:
    return {key: statistics.mean(r[key] for r in rows) for key in rows[0]}


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------


def print_table(keys, stage1: dict, stage2: dict, label="+ stage 2"):
    print(f"{'metric':<12}{'stage 1':>12}{label:>12}")
    print("-" * 36)
    for key in keys:
        pct = key.startswith(("recall", "p@", "hit"))
        fmt = (lambda v: f"{v * 100:.1f}%") if pct else (lambda v: f"{v:.4f}")
        print(f"{key:<12}{fmt(stage1[key]):>12}{fmt(stage2[key]):>12}")


def print_by_stratum(rows_by_stratum: dict[str, list[dict]], keys, relevant_sizes):
    header = f"{'stratum':<10}{'n':>5}{'mean |R|':>10}" + "".join(f"{k:>10}" for k in keys)
    print(header)
    print("-" * len(header))
    for stratum in sorted(rows_by_stratum):
        rows = rows_by_stratum[stratum]
        means = summarise(rows)
        sizes = relevant_sizes[stratum]
        line = f"{stratum:<10}{len(rows):>5}{statistics.mean(sizes):>10.0f}"
        line += "".join(f"{means[k] * 100:>9.1f}%" for k in keys)
        print(line)


# ----------------------------------------------------------------------
# Parity check: this script is not the real search engine
# ----------------------------------------------------------------------


def run_parity(queries, embeddings, pool, n, template) -> int:
    """
    Drive N queries through the real SearchEngine and compare its top 10 with the
    ranking this script computed for the same queries.

    This script talks to ChromaDB directly and never constructs a SearchEngine, so
    without this check its numbers describe the index and the encoder rather than
    the served path. This project has already shipped a documented parameter that
    the served path silently discarded; the gap gets closed, not noted.

    Compared against the stage-2 ranking, because that is what SearchEngine
    returns by default.
    """
    import asyncio

    from search_engine import SearchEngine

    if settings.PROMPT_TEMPLATE_MODE != template:
        raise SystemExit(
            f"parity needs both sides to template identically: evaluator "
            f"--template {template!r} vs settings.PROMPT_TEMPLATE_MODE "
            f"{settings.PROMPT_TEMPLATE_MODE!r}"
        )

    print(f"\nparity check: {n} queries through SearchEngine.search_text\n")
    engine = SearchEngine()

    mismatches = []
    for i in range(min(n, len(queries))):
        raw = query_pool(engine.collection, embeddings[i], pool)
        mine = rescore(raw)[:10]

        response = asyncio.run(engine.search_text(queries[i]["text"], top_k=10))
        theirs = [r.image_id for r in response.results]

        if mine != theirs:
            mismatches.append((queries[i]["text"], mine, theirs))

    if mismatches:
        print(f"MISMATCH on {len(mismatches)}/{n} queries")
        for text, mine, theirs in mismatches[:3]:
            print(f"  query   : {text!r}")
            print(f"  evaluator: {mine}")
            print(f"  engine   : {theirs}")
        return 1

    print(f"OK -- top 10 identical on all {n} queries")
    return 0


# ----------------------------------------------------------------------
# Query helpers
# ----------------------------------------------------------------------


def query_pool(collection, embedding, pool):
    return collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=pool,
        include=["embeddings"],
    )


def load_rerank_space(client, device, texts, template):
    """Open the ViT-L/14 collection and encode the queries in its 768-D space.

    Stage 1 still searches in ViT-B/32, so the 50 candidates are the same ones. This
    measures what the server would do: reorder those same 50 with a better model,
    which can never beat recall@50.
    """
    name = settings.RERANK_COLLECTION_NAME
    if name not in {c.name for c in client.list_collections()}:
        raise SystemExit(
            f"collection {name!r} does not exist.\n"
            "Build it with notebooks/03_colab_index_vitl14.ipynb, then import it "
            "with scripts/import_vitl14.py"
        )
    collection = client.get_collection(name)
    print(f"rerank space: {name}, {collection.count()} embeddings")

    stored = collection.get(include=["embeddings"])
    vectors = np.asarray(stored["embeddings"], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
    by_id = dict(zip(stored["ids"], vectors, strict=True))

    print(f"loading CLIP {settings.CLIP_RERANK_MODEL} for the query side ...")
    model, _ = clip.load(settings.CLIP_RERANK_MODEL, device=device)
    model.eval()

    t0 = time.time()
    query_embeddings = encode_queries(model, device, texts, template)
    print(f"encoded {len(texts)} queries in ViT-L/14 space in {time.time() - t0:.1f}s\n")

    return {"by_id": by_id, "queries": query_embeddings}


def rescore_vitl14(rerank, ids, i):
    """Reorder one candidate pool by ViT-L/14 similarity."""
    vectors = np.stack([rerank["by_id"][candidate] for candidate in ids])
    scores = vectors @ rerank["queries"][i]
    return [ids[j] for j in np.argsort(-scores)]


def rescore(raw, embedding=None):
    """Stage 2: exact cosine over the same candidates ChromaDB returned."""
    ids = raw["ids"][0]
    if embedding is None:
        return ids
    candidates = np.array(raw["embeddings"][0], dtype=np.float32)
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-8
    exact = candidates @ embedding
    return [ids[j] for j in np.argsort(-exact)]


# ----------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="queries to run; 0 = all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--queries", help="phrase query set from build_query_set.py")
    parser.add_argument("--template", default="off", choices=TEMPLATE_MODES)
    parser.add_argument("--save-scores", help="write per-query scores as JSON")
    parser.add_argument(
        "--parity",
        type=int,
        default=0,
        help="also run N queries through SearchEngine and compare top 10",
    )
    parser.add_argument("--pool", type=int, default=CANDIDATE_POOL)
    parser.add_argument(
        "--rerank",
        default="none",
        choices=["none", "vit-l14"],
        help="stage 2 to measure; vit-l14 needs the images_vitl14 collection",
    )
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_collection("images")
    indexed_ids = sorted(collection.get(include=[])["ids"])
    index_hash = hashlib.sha256("\n".join(indexed_ids).encode()).hexdigest()
    print(f"index: {len(indexed_ids)} images, sha256 {index_hash[:16]}")

    if args.queries:
        queries = load_phrase_queries(args.queries, index_hash)
        scorer, metric_keys = score_set_truth, [f"p@{k}" for k in PRECISION_K_LIST] + ["hit@1"]
        print(f"phrase mode: {len(queries)} queries from {args.queries}")
    else:
        if not os.path.isfile(CAPTIONS_PATH):
            print(f"missing {CAPTIONS_PATH}", file=sys.stderr)
            return 1
        queries = load_caption_pairs(set(indexed_ids), args.n, args.seed)
        ks = recall_ks(args.pool)
        scorer = partial(score_single_truth, ks=ks)
        metric_keys = [f"recall@{k}" for k in ks] + ["mrr"]
        print(f"caption mode: {len(queries)} caption-image pairs (seed {args.seed})")

    print(f"template: {args.template}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(settings.CLIP_RETRIEVAL_MODEL, device=device)
    model.eval()
    print(f"CLIP {settings.CLIP_RETRIEVAL_MODEL} on {device}")

    t0 = time.time()
    embeddings = encode_queries(model, device, [q["text"] for q in queries], args.template)
    encode_s = time.time() - t0
    print(f"encoded {len(queries)} queries in {encode_s:.1f}s\n")

    rerank = None
    if args.rerank == "vit-l14":
        rerank = load_rerank_space(client, device, [q["text"] for q in queries], args.template)

    stage1_rows, stage2_rows = [], []
    per_query = {}
    rows_by_stratum = defaultdict(list)
    relevant_sizes = defaultdict(list)
    reordered = 0
    t0 = time.time()

    rerank_ms = []
    for i, query in enumerate(queries):
        raw = query_pool(collection, embeddings[i], args.pool)
        ids = raw["ids"][0]
        if rerank is None:
            rescored = rescore(raw, embeddings[i])
        else:
            t_rerank = time.time()
            rescored = rescore_vitl14(rerank, ids, i)
            rerank_ms.append((time.time() - t_rerank) * 1000)

        s1 = scorer(ids, query["relevant"])
        s2 = scorer(rescored, query["relevant"])
        stage1_rows.append(s1)
        stage2_rows.append(s2)
        rows_by_stratum[query["stratum"]].append(s2)
        relevant_sizes[query["stratum"]].append(len(query["relevant"]))
        per_query[query["id"]] = {"stratum": query["stratum"], **s2}
        if rescored[:10] != ids[:10]:
            reordered += 1

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(queries)}", end="\r")

    elapsed = time.time() - t0
    print(f"\nqueried in {elapsed:.1f}s ({elapsed / len(queries) * 1000:.1f} ms/query)\n")

    stage1, stage2 = summarise(stage1_rows), summarise(stage2_rows)
    label = "+ vit-l14" if rerank else "+ stage 2"
    print_table(metric_keys, stage1, stage2, label=label)

    if args.queries:
        print()
        print_by_stratum(rows_by_stratum, metric_keys, relevant_sizes)

    print(
        f"\nstage 2 changed the top 10 for {reordered}/{len(queries)} queries "
        f"({reordered / len(queries) * 100:.1f}%)"
    )
    if not args.queries:
        print(
            f"MRR is computed over a {args.pool}-candidate pool; misses score 0. "
            f"recall@{args.pool} is the pool ceiling -- no reranking over this pool "
            "can exceed it."
        )

    if rerank_ms:
        rerank_ms.sort()
        print(
            f"vit-l14 rerank cost: {statistics.mean(rerank_ms):.1f} ms/query mean, "
            f"{rerank_ms[len(rerank_ms) // 2]:.1f} ms median, "
            f"{rerank_ms[int(len(rerank_ms) * 0.95)]:.1f} ms p95 "
            "(excludes the one-off query encode)"
        )

    if args.save_scores:
        payload = {
            "mode": "phrase" if args.queries else "caption",
            "template": args.template,
            "rerank": args.rerank,
            "seed": args.seed,
            "pool": args.pool,
            "queries_file": args.queries,
            "n": len(queries),
            "index_size": len(indexed_ids),
            "index_sha256": index_hash,
            "clip_model": settings.CLIP_RETRIEVAL_MODEL,
            "device": device,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "encode_seconds": round(encode_s, 1),
            "query_seconds": round(elapsed, 1),
            "stage1_mean": stage1,
            "stage2_mean": stage2,
            "stage2_reordered_top10": reordered,
            "per_query": per_query,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.save_scores)), exist_ok=True)
        with open(args.save_scores, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
            f.write("\n")
        print(f"\nper-query scores written to {args.save_scores}")

    if args.parity:
        return run_parity(queries, embeddings, args.pool, args.parity, args.template)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
