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


def test_stats_reports_the_anchors_it_loaded(client):
    import routes.system

    body = client.get("/api/stats").json()

    assert "score_anchors" in body
    assert body["score_anchors"] == routes.system.SCORE_ANCHORS
