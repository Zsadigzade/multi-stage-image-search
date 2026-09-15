import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def smoke():
    path = ROOT / "scripts" / "smoke_deploy.py"
    spec = importlib.util.spec_from_file_location("smoke_deploy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Scores copied from the ViT-L/14 container on 2026-09-15 for 'a red double decker bus'.
RERANKED = [(0.3260, 0.2616), (0.3008, 0.2555), (0.2813, 0.2409), (0.3258, 0.2402)]


def _serve(smoke, monkeypatch, pairs):
    def fake_json(base, path, method="GET", payload=None):
        n = payload["top_k"]
        rows = pairs + [pairs[-1]] * (n - len(pairs))
        return {
            "total_ms": 200.0,
            "results": [
                {"filename": f"{i}.jpg", "retrieval_score": r, "rerank_score": s}
                for i, (r, s) in enumerate(rows)
            ],
        }

    monkeypatch.setattr(smoke, "_json", fake_json)


def test_a_reranked_order_is_not_reported_as_out_of_order(smoke, monkeypatch):
    _serve(smoke, monkeypatch, RERANKED)

    smoke.check_text_search("http://x")


def test_results_out_of_rank_order_still_fail(smoke, monkeypatch):
    _serve(smoke, monkeypatch, [(0.30, 0.24), (0.30, 0.26)])

    with pytest.raises(smoke.SmokeFailure, match="out of score order"):
        smoke.check_text_search("http://x")
