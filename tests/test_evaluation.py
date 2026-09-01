"""Tests for the measurement code: prompt templating and the metric scorers.

These are fast and do not download CLIP. The slow test that proves templating
really changes an embedding, instead of only changing a setting, is in
tests/test_clip_attention.py.

The metric tests are here because the phrase benchmark on purpose does not report
recall, since with a median of 127 relevant images out of 5000 recall@10 cannot go
above 7.9%. A scorer that mixed up precision and recall would print a table that
looked fine and meant nothing.
"""

import importlib.util
import os

import pytest

from backend.models.clip_encoder import (
    PROMPT_TEMPLATES,
    TEMPLATE_MODES,
    prompt_variants,
)

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")


def _load(name: str):
    """Import a script by its path, because scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------
# Prompt templating
# ----------------------------------------------------------------------


def test_off_returns_the_query_untouched():
    assert prompt_variants("dog and couch", "off") == ["dog and couch"]


def test_single_wraps_once():
    assert prompt_variants("dog", "single") == ["a photo of a dog."]


def test_ensemble_returns_every_template_with_the_query_substituted():
    variants = prompt_variants("dog", "ensemble")
    assert len(variants) == len(PROMPT_TEMPLATES)
    assert len(set(variants)) == len(PROMPT_TEMPLATES)
    assert all("dog" in v for v in variants)


def test_unknown_mode_is_rejected_rather_than_ignored():
    with pytest.raises(ValueError):
        prompt_variants("dog", "a photo of a {}")


def test_config_rejects_an_unknown_mode():
    """A typo in .env must fail at startup, not silently disable templating."""
    from backend.config import Settings

    with pytest.raises(ValueError):
        Settings(PROMPT_TEMPLATE_MODE="ensamble")


def test_config_default_is_off():
    """Templating stays off, see reports/metrics/prompt-template.md."""
    from backend.config import Settings

    assert Settings().PROMPT_TEMPLATE_MODE == "off"
    assert set(TEMPLATE_MODES) == {"off", "single", "ensemble"}


# ----------------------------------------------------------------------
# Metric scorers
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def evaluate():
    return _load("evaluate_retrieval")


def test_single_truth_recall_and_mrr(evaluate):
    ranked = ["a", "b", "c", "d", "e", "f"]
    scores = evaluate.score_single_truth(ranked, {"c"})
    assert scores["recall@1"] == 0.0
    assert scores["recall@5"] == 1.0
    assert scores["mrr"] == pytest.approx(1 / 3)


def test_single_truth_scores_a_miss_as_zero(evaluate):
    scores = evaluate.score_single_truth(["a", "b"], {"z"})
    assert scores["mrr"] == 0.0
    assert scores["recall@50"] == 0.0


def test_recall_ks_at_the_default_pool_is_the_published_set(evaluate):
    """Every number already in reports/metrics/ was measured at these four Ks."""
    assert evaluate.recall_ks(50) == [1, 5, 10, 50]


def test_recall_ks_includes_the_pool_as_its_last_k(evaluate):
    """--pool 200 makes recall@200 the ceiling, so recall@200 must be computed.

    50 is kept so a wider sweep stays comparable to the published baseline.
    """
    assert evaluate.recall_ks(200) == [1, 5, 10, 50, 200]


def test_recall_ks_never_reports_a_k_above_the_pool(evaluate):
    """recall@50 over a 5-candidate ranking is recall@5 wearing a bigger number."""
    assert evaluate.recall_ks(5) == [1, 5]
    assert evaluate.recall_ks(1) == [1]


def test_single_truth_reports_the_ceiling_k_the_run_claims(evaluate):
    """The bug: --pool 200 printed 'recall@200 is the pool ceiling' and never computed it."""
    ranked = [f"img{i}" for i in range(200)]
    scores = evaluate.score_single_truth(ranked, {"img150"}, ks=evaluate.recall_ks(200))
    assert scores["recall@200"] == 1.0
    assert scores["recall@50"] == 0.0


def test_set_truth_is_precision_not_recall(evaluate):
    """Two of the top ten are relevant out of 40 relevant images: P@10 is 0.2."""
    ranked = ["r1", "x", "r2"] + [f"x{i}" for i in range(7)]
    relevant = {f"r{i}" for i in range(1, 41)}
    scores = evaluate.score_set_truth(ranked, relevant)
    assert scores["p@10"] == pytest.approx(0.2)
    assert scores["p@5"] == pytest.approx(0.4)
    assert "recall@10" not in scores


def test_set_truth_hit_at_1_reads_rank_one_only(evaluate):
    relevant = {"a", "z"}
    assert evaluate.score_set_truth(["a", "q"], relevant)["hit@1"] == 1.0
    assert evaluate.score_set_truth(["q", "a"], relevant)["hit@1"] == 0.0


def test_set_truth_handles_an_empty_ranking(evaluate):
    assert evaluate.score_set_truth([], {"a"}) == {"p@5": 0.0, "p@10": 0.0, "hit@1": 0.0}


# ----------------------------------------------------------------------
# Paired comparison
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def compare():
    return _load("compare_runs")


def _run(scores: dict, **meta) -> dict:
    payload = {
        "mode": "phrase",
        "queries_file": "eval/phrase_queries_v1.json",
        "index_sha256": "abc",
        "pool": 50,
        "template": "off",
        "index_size": 5000,
        "per_query": {k: {"stratum": "single", "p@10": v} for k, v in scores.items()},
    }
    payload.update(meta)
    return payload


def test_refuses_to_pair_runs_from_different_query_sets(compare):
    a = _run({"q1": 0.1})
    b = _run({"q1": 0.1}, queries_file="eval/other.json")
    with pytest.raises(SystemExit):
        compare.check_comparable(a, b)


def test_refuses_to_pair_runs_over_different_indexes(compare):
    a, b = _run({"q1": 0.1}), _run({"q1": 0.1}, index_sha256="def")
    with pytest.raises(SystemExit):
        compare.check_comparable(a, b)


def test_refuses_when_the_queries_do_not_line_up(compare):
    with pytest.raises(SystemExit):
        compare.check_comparable(_run({"q1": 0.1}), _run({"q2": 0.1}))


def test_a_real_shift_is_called_improved(compare):
    import numpy as np

    low, high = compare.bootstrap_ci(np.full(200, 0.2))
    assert compare.verdict(low, high) == "improved"


def test_noise_around_zero_is_not_called_a_win(compare):
    """The whole point: a small positive mean with a CI over zero is not a result."""
    import numpy as np

    rng = np.random.default_rng(0)
    diffs = rng.normal(0.001, 0.2, size=300)
    low, high = compare.bootstrap_ci(diffs)
    assert low < 0 < high
    assert compare.verdict(low, high) == "no detectable change"
