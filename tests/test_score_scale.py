import json

import pytest
from score_scale import load_anchors, to_strength

GOOD = {
    "anchors": {
        "text": {"floor": 0.24, "ceiling": 0.34},
        "image": {"floor": 0.47, "ceiling": 0.92},
    }
}


def _write(tmp_path, payload):
    path = tmp_path / "score-anchors.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_anchors_load_from_the_measured_file(tmp_path):
    anchors = load_anchors(_write(tmp_path, GOOD))

    assert anchors == {
        "text": {"floor": 0.24, "ceiling": 0.34},
        "image": {"floor": 0.47, "ceiling": 0.92},
    }


def test_a_missing_file_reports_no_scale_rather_than_a_default(tmp_path):
    assert load_anchors(str(tmp_path / "nothing.json")) is None


@pytest.mark.parametrize(
    "payload",
    [
        {"anchors": {"text": {"floor": 0.24, "ceiling": 0.34}}},
        {"anchors": {"text": {"floor": 0.34, "ceiling": 0.24}, "image": GOOD["anchors"]["image"]}},
        {"nope": {}},
    ],
    ids=["mode-missing", "ceiling-below-floor", "wrong-shape"],
)
def test_unusable_anchors_are_treated_as_absent(tmp_path, payload):
    assert load_anchors(_write(tmp_path, payload)) is None


def test_strength_spans_the_measured_band():
    anchors = GOOD["anchors"]

    assert to_strength(0.24, anchors, "text") == pytest.approx(0.0)
    assert to_strength(0.29, anchors, "text") == pytest.approx(0.5)
    assert to_strength(0.34, anchors, "text") == pytest.approx(1.0)


def test_strength_is_clamped_outside_the_measured_band():
    anchors = GOOD["anchors"]

    assert to_strength(0.10, anchors, "text") == 0.0
    assert to_strength(0.99, anchors, "text") == 1.0


def test_the_two_modes_do_not_share_a_scale():
    anchors = GOOD["anchors"]

    assert to_strength(0.50, anchors, "image") < 0.1
    assert to_strength(0.50, anchors, "text") == 1.0


RERANKED = {
    **GOOD,
    "rerank_anchors": {"ViT-L/14": {"text": {"floor": 0.19, "ceiling": 0.27}}},
}


def test_a_loaded_reranker_is_scaled_by_the_band_measured_in_its_own_space(tmp_path):
    anchors = load_anchors(_write(tmp_path, RERANKED), rerank_model="ViT-L/14")

    assert anchors["text"] == {"floor": 0.19, "ceiling": 0.27}
    assert anchors["image"] == GOOD["anchors"]["image"]


def test_no_reranker_keeps_the_retrieval_space_band(tmp_path):
    anchors = load_anchors(_write(tmp_path, RERANKED), rerank_model=None)

    assert anchors["text"] == GOOD["anchors"]["text"]


# A ViT-L/14 score read against ViT-B/32's band put every bar at zero. A reranker with no
# band of its own gets no bar, which the interface already handles, not a borrowed one.
def test_a_reranker_with_no_measured_band_gets_none_rather_than_another_models(tmp_path):
    anchors = load_anchors(_write(tmp_path, GOOD), rerank_model="ViT-L/14")

    assert anchors["text"] is None
    assert anchors["image"] == GOOD["anchors"]["image"]


def test_an_unusable_rerank_band_is_treated_as_unmeasured(tmp_path):
    payload = {**GOOD, "rerank_anchors": {"ViT-L/14": {"text": {"floor": 0.3, "ceiling": 0.2}}}}

    assert load_anchors(_write(tmp_path, payload), rerank_model="ViT-L/14")["text"] is None


def test_stats_reports_the_anchors_it_loaded(client):
    import routes.system

    body = client.get("/api/stats").json()

    assert "score_anchors" in body
    assert body["score_anchors"] == routes.system.SCORE_ANCHORS[None]


def test_stats_scales_text_by_the_band_of_the_reranker_that_is_loaded(client, engine, monkeypatch):
    import routes.system

    table = {None: {"text": "retrieval band"}, "ViT-L/14": {"text": "rerank band"}}
    monkeypatch.setattr(routes.system, "SCORE_ANCHORS", table)

    engine.active_rerank_model = "ViT-L/14"
    assert client.get("/api/stats").json()["score_anchors"] == {"text": "rerank band"}

    engine.active_rerank_model = None
    assert client.get("/api/stats").json()["score_anchors"] == {"text": "retrieval band"}
