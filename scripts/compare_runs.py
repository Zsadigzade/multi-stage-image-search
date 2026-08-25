"""
Compare two evaluation runs as paired samples.

Two runs of scripts/evaluate_retrieval.py over the same query set differ only in
the condition under test, and every query appears in both. That makes them paired
samples, and paired samples are compared per query — not by subtracting one mean
from the other.

This matters because the unpaired noise floor is large: at n = 5000 the 1-sigma
standard error on caption R@1 is about 0.65 pp, so a 1 pp gap read off two means
is inside drift. This project has already published a "+18.7 ms" result that was
entirely measurement drift. Per-query pairing removes almost all of that variance,
because both conditions see the same query.

Reported per metric: the mean difference (B - A) and a bootstrap 95% confidence
interval over the per-query differences.

    improved            CI lies entirely above 0
    regressed           CI lies entirely below 0
    no detectable change CI contains 0   <-- reported as such, never as a small win

    python scripts/compare_runs.py baseline.json ensemble.json
    python scripts/compare_runs.py a.json b.json --by-stratum
"""
import argparse
import json
import sys

import numpy as np

BOOTSTRAP_SEED = 20260825
RESAMPLES = 10000


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_comparable(a: dict, b: dict) -> None:
    """A paired test on unpaired data is worse than no test."""
    for field in ("mode", "queries_file", "index_sha256", "pool"):
        if a.get(field) != b.get(field):
            raise SystemExit(
                f"runs are not comparable: {field} differs "
                f"({a.get(field)!r} vs {b.get(field)!r})"
            )
    if set(a["per_query"]) != set(b["per_query"]):
        only_a = len(set(a["per_query"]) - set(b["per_query"]))
        only_b = len(set(b["per_query"]) - set(a["per_query"]))
        raise SystemExit(
            f"query sets differ: {only_a} only in A, {only_b} only in B"
        )


def bootstrap_ci(diffs: np.ndarray, resamples: int = RESAMPLES) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(low: float, high: float) -> str:
    if low > 0:
        return "improved"
    if high < 0:
        return "regressed"
    return "no detectable change"


def compare(a: dict, b: dict, ids: list[str], metrics: list[str], label: str) -> None:
    print(f"\n{label}  (n = {len(ids)})")
    header = f"{'metric':<10}{'A':>9}{'B':>9}{'delta':>9}{'95% CI':>20}   verdict"
    print(header)
    print("-" * len(header))

    for metric in metrics:
        va = np.array([a["per_query"][i][metric] for i in ids], dtype=float)
        vb = np.array([b["per_query"][i][metric] for i in ids], dtype=float)
        diffs = vb - va
        low, high = bootstrap_ci(diffs)
        print(
            f"{metric:<10}"
            f"{va.mean() * 100:>8.1f}%"
            f"{vb.mean() * 100:>8.1f}%"
            f"{diffs.mean() * 100:>+8.2f}%"
            f"{f'[{low * 100:+.2f}, {high * 100:+.2f}]':>20}"
            f"   {verdict(low, high)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", help="baseline scores JSON")
    parser.add_argument("run_b", help="scores JSON for the condition under test")
    parser.add_argument("--by-stratum", action="store_true")
    args = parser.parse_args()

    a, b = load(args.run_a), load(args.run_b)
    check_comparable(a, b)

    ids = sorted(a["per_query"])
    metrics = [k for k in a["per_query"][ids[0]] if k != "stratum"]

    print(f"A: {args.run_a}  template={a['template']}")
    print(f"B: {args.run_b}  template={b['template']}")
    print(f"index {a['index_size']} images, sha256 {a['index_sha256'][:16]}")
    print(f"paired bootstrap, {RESAMPLES} resamples, seed {BOOTSTRAP_SEED}")

    compare(a, b, ids, metrics, "all queries")

    if args.by_stratum:
        strata = sorted({a["per_query"][i]["stratum"] for i in ids})
        for stratum in strata:
            subset = [i for i in ids if a["per_query"][i]["stratum"] == stratum]
            compare(a, b, subset, metrics, f"stratum: {stratum}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
