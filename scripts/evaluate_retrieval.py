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
CANDIDATE_POOL = 50
BASE_TOP_K_LIST = [1, 5, 10, 50]
PRECISION_K_LIST = [5, 10]


def recall_ks(pool: int) -> list[int]:
    return sorted({k for k in BASE_TOP_K_LIST if k <= pool} | {pool})


def load_caption_pairs(indexed_ids: set[str], n: int, seed: int) -> list[dict]:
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


def encode_queries(model, device, texts, template, batch_size=256):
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


def score_single_truth(ranked: list[str], relevant: set[str], ks: list[int] | None = None) -> dict:
    truth = next(iter(relevant))
    result = {f"recall@{k}": float(truth in ranked[:k]) for k in (ks or BASE_TOP_K_LIST)}
    result["mrr"] = 1.0 / (ranked.index(truth) + 1) if truth in ranked else 0.0
    return result


def score_set_truth(ranked: list[str], relevant: set[str]) -> dict:
    result = {f"p@{k}": sum(1 for r in ranked[:k] if r in relevant) / k for k in PRECISION_K_LIST}
    result["hit@1"] = float(bool(ranked) and ranked[0] in relevant)
    return result


def summarise(rows: list[dict]) -> dict:
    return {key: statistics.mean(r[key] for r in rows) for key in rows[0]}


def print_table(keys, stage1: dict, stage2: dict, label="+ stage 2"):
    print(f"{'metric':<12}{'stage 1':>12}{label:>12}")
    print("-" * 36)
    for key in keys:
        pct = key.startswith(("recall", "p@", "hit"))
        fmt = (lambda v: f"{v * 100:.1f}%") if pct else (lambda v: f"{v:.4f}")
        print(f"{key:<12}{fmt(stage1[key]):>12}{fmt(stage2[key]):>12}")


def precision_ceiling(sizes: list[int], k: int) -> float:
    """The best P@k a flawless ranker could score on these queries.

    P@k divides by k whatever |R| is, so a query with fewer than k relevant images
    caps below 1.0 and no ranking can reach it. The mean of |R| hides this: the pair
    stratum averages 18 relevant images and 40% of its queries have fewer than ten.
    This is the same shape as the Recall@10 ceiling of 7.9% that PART1_PROTOCOL
    section 1 was written around; a stratum's headline number is unreadable without it.
    """
    return statistics.mean(min(size, k) / k for size in sizes)


def print_by_stratum(rows_by_stratum: dict[str, list[dict]], keys, relevant_sizes):
    # A ceiling beside EVERY p@k, not just the first one. Showing it for p@5 alone
    # would have printed 100% for all three strata -- PAIR_MIN is 5, so the cap does
    # not bite until k = 10 -- and hidden the number the column exists to show.
    ceilings = {key: int(key.split("@")[1]) for key in keys if key.startswith("p@")}

    columns = []
    for key in keys:
        if key in ceilings:
            columns.append((f"{key} max", key))
        columns.append((key, key))

    header = f"{'stratum':<10}{'n':>5}{'mean |R|':>10}" + "".join(
        f"{label:>10}" for label, _ in columns
    )
    print(header)
    print("-" * len(header))
    for stratum in sorted(rows_by_stratum):
        rows = rows_by_stratum[stratum]
        means = summarise(rows)
        sizes = relevant_sizes[stratum]
        line = f"{stratum:<10}{len(rows):>5}{statistics.mean(sizes):>10.0f}"
        for label, key in columns:
            value = (
                precision_ceiling(sizes, ceilings[key]) if label.endswith(" max") else means[key]
            )
            line += f"{value * 100:>9.1f}%"
        print(line)
    if ceilings:
        print()
        print(
            "A `p@k max` column is the best p@k a flawless ranker could score on that "
            "stratum: p@k divides by k however few relevant images a query has."
        )


def run_parity(queries, embeddings, pool, n, template) -> int:
    import asyncio

    from retrieval_engine import RetrievalEngine

    if settings.PROMPT_TEMPLATE_MODE != template:
        raise SystemExit(
            f"parity needs both sides to template identically: evaluator "
            f"--template {template!r} vs settings.PROMPT_TEMPLATE_MODE "
            f"{settings.PROMPT_TEMPLATE_MODE!r}"
        )

    print(f"\nparity check: {n} queries through RetrievalEngine.retrieve_text\n")
    engine = RetrievalEngine()

    # The evaluator emulates exact cosine over the pool, which is what stage 2 does
    # in its default mode. If the engine is reranking with a different model, the two
    # sides are computing different things and a mismatch would be misread as a
    # pipeline bug rather than as this check no longer applying.
    mode = engine.rerank_mode()
    if mode != "exact-cosine":
        raise SystemExit(
            f"the engine's stage 2 is in {mode!r} mode and this check emulates "
            "'exact-cosine'. Parity would be comparing two different rankings."
        )

    mismatches = []
    for i in range(min(n, len(queries))):
        raw = query_pool(engine.collection, embeddings[i], pool)
        # With no embedding, rescore returns the raw HNSW order -- stage 1 only --
        # while the engine returns stage 1 + stage 2. It passed from 2026-08-26 to
        # 2026-09-07 because stage 2 reorders 1 query in 5000, so the check could not
        # fail for the reason it exists: it would have gone green through a broken
        # stage 2.
        mine = rescore(raw, embeddings[i])[:10]

        response = asyncio.run(engine.retrieve_text(queries[i]["text"], top_k=10))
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


def query_pool(collection, embedding, pool):
    return collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=pool,
        include=["embeddings"],
    )


def load_rerank_space(client, device, texts, template):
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
    vectors = np.stack([rerank["by_id"][candidate] for candidate in ids])
    scores = vectors @ rerank["queries"][i]
    return [ids[j] for j in np.argsort(-scores)]


def rescore(raw, embedding=None):
    ids = raw["ids"][0]
    if embedding is None:
        return ids
    candidates = np.array(raw["embeddings"][0], dtype=np.float32)
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-8
    exact = candidates @ embedding
    return [ids[j] for j in np.argsort(-exact)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure text search accuracy on the local index: captions or phrases."
    )
    parser.add_argument("--n", type=int, default=1000, help="queries to run; 0 = all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--queries", help="phrase query set from build_query_set.py")
    parser.add_argument("--template", default="off", choices=TEMPLATE_MODES)
    parser.add_argument("--save-scores", help="write per-query scores as JSON")
    parser.add_argument(
        "--parity",
        type=int,
        default=0,
        help="also run N queries through RetrievalEngine and compare top 10",
    )
    parser.add_argument("--pool", type=int, default=CANDIDATE_POOL)
    parser.add_argument(
        "--rerank",
        default="none",
        choices=["none", "vit-l14"],
        help="stage 2 to measure; vit-l14 needs the images_vitl14 collection",
    )
    return parser.parse_args(argv)


def build_query_set(args, indexed_ids: list[str], index_hash: str):
    if args.queries:
        queries = load_phrase_queries(args.queries, index_hash)
        metric_keys = [f"p@{k}" for k in PRECISION_K_LIST] + ["hit@1"]
        print(f"phrase mode: {len(queries)} queries from {args.queries}")
        return queries, score_set_truth, metric_keys

    if not os.path.isfile(CAPTIONS_PATH):
        raise SystemExit(f"missing {CAPTIONS_PATH}")

    queries = load_caption_pairs(set(indexed_ids), args.n, args.seed)
    ks = recall_ks(args.pool)
    metric_keys = [f"recall@{k}" for k in ks] + ["mrr"]
    print(f"caption mode: {len(queries)} caption-image pairs (seed {args.seed})")
    return queries, partial(score_single_truth, ks=ks), metric_keys


def encode_query_side(args, queries):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(settings.CLIP_RETRIEVAL_MODEL, device=device)
    model.eval()
    print(f"CLIP {settings.CLIP_RETRIEVAL_MODEL} on {device}")

    t0 = time.time()
    embeddings = encode_queries(model, device, [q["text"] for q in queries], args.template)
    encode_s = time.time() - t0
    print(f"encoded {len(queries)} queries in {encode_s:.1f}s\n")
    return device, embeddings, encode_s


def run_queries(collection, queries, embeddings, scorer, pool, rerank):
    stage1_rows, stage2_rows = [], []
    per_query = {}
    rows_by_stratum = defaultdict(list)
    relevant_sizes = defaultdict(list)
    reordered = 0
    rerank_ms = []

    t0 = time.time()
    for i, query in enumerate(queries):
        raw = query_pool(collection, embeddings[i], pool)
        ids = raw["ids"][0]
        if rerank is None:
            rescored = rescore(raw, embeddings[i])
        else:
            t_rerank = time.time()
            rescored = rescore_vitl14(rerank, ids, i)
            rerank_ms.append((time.time() - t_rerank) * 1000)

        stage1_rows.append(scorer(ids, query["relevant"]))
        s2 = scorer(rescored, query["relevant"])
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

    return {
        "stage1": summarise(stage1_rows),
        "stage2": summarise(stage2_rows),
        "per_query": per_query,
        "rows_by_stratum": rows_by_stratum,
        "relevant_sizes": relevant_sizes,
        "reordered": reordered,
        "rerank_ms": rerank_ms,
        "query_seconds": elapsed,
    }


def report(args, queries, metric_keys, run, rerank) -> None:
    print_table(
        metric_keys,
        run["stage1"],
        run["stage2"],
        label="+ vit-l14" if rerank else "+ stage 2",
    )

    if args.queries:
        print()
        print_by_stratum(run["rows_by_stratum"], metric_keys, run["relevant_sizes"])

    reordered = run["reordered"]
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

    rerank_ms = sorted(run["rerank_ms"])
    if rerank_ms:
        print(
            f"vit-l14 rerank cost: {statistics.mean(rerank_ms):.1f} ms/query mean, "
            f"{rerank_ms[len(rerank_ms) // 2]:.1f} ms median, "
            f"{rerank_ms[int(len(rerank_ms) * 0.95)]:.1f} ms p95 "
            "(excludes the one-off query encode)"
        )


def save_scores(path, args, queries, indexed_ids, index_hash, device, encode_s, run) -> None:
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
        "query_seconds": round(run["query_seconds"], 1),
        "stage1_mean": run["stage1"],
        "stage2_mean": run["stage2"],
        "stage2_reordered_top10": run["reordered"],
        "per_query": run["per_query"],
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
        f.write("\n")
    print(f"\nper-query scores written to {path}")


def main() -> int:
    args = parse_args()

    client = chromadb.PersistentClient(path=settings.DB_PATH)
    collection = client.get_collection("images")
    indexed_ids = sorted(collection.get(include=[])["ids"])
    index_hash = hashlib.sha256("\n".join(indexed_ids).encode()).hexdigest()
    print(f"index: {len(indexed_ids)} images, sha256 {index_hash[:16]}")

    queries, scorer, metric_keys = build_query_set(args, indexed_ids, index_hash)
    print(f"template: {args.template}\n")

    device, embeddings, encode_s = encode_query_side(args, queries)

    rerank = None
    if args.rerank == "vit-l14":
        rerank = load_rerank_space(client, device, [q["text"] for q in queries], args.template)

    run = run_queries(collection, queries, embeddings, scorer, args.pool, rerank)
    report(args, queries, metric_keys, run, rerank)

    if args.save_scores:
        save_scores(args.save_scores, args, queries, indexed_ids, index_hash, device, encode_s, run)

    if args.parity:
        return run_parity(queries, embeddings, args.pool, args.parity, args.template)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
