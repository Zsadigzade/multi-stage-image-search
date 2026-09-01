"""Tests for the measured score scale behind the result strength bar.

The badge used to render `raw_cosine * 100` as a percent. Cross-modal CLIP cosine
does not span 0..1: measured on this index, a nonsense text query scores about
0.24 and a good match about 0.34, so every card on a page showed nearly the same
number and a query that meant nothing still showed 24%.

These tests pin two things: that the scale is read from measured data rather than
guessed, and that an absent or broken anchors file degrades to "no scale" instead
of to a plausible-looking wrong one.
"""

import json

import pytest

from backend.score_scale import load_anchors, to_strength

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
    """Absent anchors must be visible as absent.

    A deployment can ship without reports/. Returning a plausible default here
    would put a scale on screen that nobody measured, and it would be
    indistinguishable from the real one -- the same class of error as reporting a
    configured model instead of the loaded one.
    """
    assert load_anchors(str(tmp_path / "nothing.json")) is None


@pytest.mark.parametrize(
    "payload",
    [
        {"anchors": {"text": {"floor": 0.24, "ceiling": 0.34}}},  # image mode missing
        {"anchors": {"text": {"floor": 0.34, "ceiling": 0.24}, "image": GOOD["anchors"]["image"]}},
        {"nope": {}},
    ],
    ids=["mode-missing", "ceiling-below-floor", "wrong-shape"],
)
def test_unusable_anchors_are_treated_as_absent(tmp_path, payload):
    """Half a scale is worse than none: it would mislabel every result silently."""
    assert load_anchors(_write(tmp_path, payload)) is None


def test_strength_spans_the_measured_band():
    anchors = GOOD["anchors"]

    assert to_strength(0.24, anchors, "text") == pytest.approx(0.0)
    assert to_strength(0.29, anchors, "text") == pytest.approx(0.5)
    assert to_strength(0.34, anchors, "text") == pytest.approx(1.0)


def test_strength_is_clamped_outside_the_measured_band():
    """The ceiling is a p99, not a maximum, so real scores can sit outside it."""
    anchors = GOOD["anchors"]

    assert to_strength(0.10, anchors, "text") == 0.0
    assert to_strength(0.99, anchors, "text") == 1.0


def test_the_two_modes_do_not_share_a_scale():
    """Image-to-image is within one modality and runs far higher than text.

    On a shared scale a mediocre image match would outrank every text result on
    the page, which is what motivated separate anchors in the first place.
    """
    anchors = GOOD["anchors"]

    # 0.5 is a poor image match but far above any text score.
    assert to_strength(0.50, anchors, "image") < 0.1
    assert to_strength(0.50, anchors, "text") == 1.0


def test_stats_reports_the_anchors_it_loaded(client):
    """Whatever the API says the scale is, that is what the UI will draw."""
    import backend.app as appmod

    body = client.get("/api/stats").json()

    assert "score_anchors" in body
    assert body["score_anchors"] == appmod.SCORE_ANCHORS
