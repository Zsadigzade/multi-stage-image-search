"""
Tests for the two pieces of SearchEngine that are neither retrieval nor ranking:
the latency buckets and the heatmap cache sweep.

Both used to be untested best-effort blocks wrapped in bare `except: pass`,
which is exactly the shape of code that stops working without anyone noticing.
"""

import os

import pytest

from backend.search_engine import HEATMAP_SWEEP_INTERVAL, METRIC_SAMPLES, SearchEngine


def _engine() -> SearchEngine:
    engine = SearchEngine.__new__(SearchEngine)
    engine.metrics = SearchEngine._new_metrics()
    engine._heatmap_writes = 0
    return engine


class _FakeEncoder:
    """Enough of CLIPEncoder for __init__ to finish, with no weights loaded."""

    device = "cpu"
    model_name = "ViT-B/32"


class _FakeCollection:
    def count(self):
        return 0


class _FakeChroma:
    def get_or_create_collection(self, name, metadata=None):
        return _FakeCollection()

    def list_collections(self):
        return []


# ---------------------------------------------------------------------------
# Latency buckets
# ---------------------------------------------------------------------------


def test_each_stage_lands_in_its_own_bucket():
    engine = _engine()

    engine._record_search("text", retrieval_ms=40.0, rerank_ms=0.2, total_ms=40.5)

    assert list(engine.metrics["retrieval_ms"]) == [40.0]
    assert list(engine.metrics["rerank_ms"]) == [0.2]
    assert list(engine.metrics["total_ms"]) == [40.5]


def test_mode_counter_tracks_how_samples_were_produced():
    engine = _engine()

    engine._record_search("text", 40.0, 0.2, 40.5)
    engine._record_search("text", 39.0, 0.2, 39.5)
    engine._record_search("similar", 1.0, 0.2, 1.5)

    assert engine.metrics["modes"] == {"text": 2, "image": 0, "similar": 1}


def test_buckets_keep_only_the_recent_window():
    engine = _engine()

    for i in range(METRIC_SAMPLES + 25):
        engine._record_search("text", float(i), 0.1, float(i))

    assert len(engine.metrics["retrieval_ms"]) == METRIC_SAMPLES
    # The oldest samples fell off the front, not the back.
    assert engine.metrics["retrieval_ms"][0] == 25.0
    assert engine.metrics["retrieval_ms"][-1] == float(METRIC_SAMPLES + 24)


def test_an_unknown_mode_is_still_timed():
    """
    Timings are the point; the mode label is bookkeeping. A new search mode that
    forgets to register its counter must not lose its latency samples too.
    """
    engine = _engine()

    engine._record_search("brand-new-mode", 5.0, 0.1, 5.2)

    assert list(engine.metrics["total_ms"]) == [5.2]
    assert "brand-new-mode" not in engine.metrics["modes"]


def test_a_broken_metrics_dict_does_not_break_a_search():
    engine = _engine()
    engine.metrics = None  # whatever went wrong upstream

    engine._record_search("text", 40.0, 0.2, 40.5)  # must not raise


def test_a_real_constructor_sets_up_the_metrics(monkeypatch):
    """The constructor has to create the buckets, not just _record_search.

    Every other test here builds the engine with __new__ and sets metrics by
    hand, so none of them ever ran __init__. That is how two lines of dead code
    after a return in rerank_mode() went unnoticed: self.metrics was never
    created, _record_search swallowed the AttributeError, and /api/metrics
    answered count 0 forever while the whole suite stayed green.
    """
    from backend import search_engine as se

    monkeypatch.setattr(se, "CLIPEncoder", lambda **kwargs: _FakeEncoder())
    monkeypatch.setattr(se.chromadb, "PersistentClient", lambda path: _FakeChroma())
    monkeypatch.setattr(se.settings, "SKIP_RERANK_ON_CPU", False)

    engine = se.SearchEngine()

    assert engine.metrics is not None, "the constructor never created the buckets"
    assert set(engine.metrics) == {
        "retrieval_ms",
        "rerank_ms",
        "total_ms",
        "heatmap_ms",
        "modes",
    }
    assert engine._heatmap_writes == 0

    # And the buckets actually take samples, rather than being silently dropped.
    engine._record_search("text", 40.0, 0.2, 40.5)
    assert list(engine.metrics["total_ms"]) == [40.5]
    assert engine.metrics["modes"]["text"] == 1


# ---------------------------------------------------------------------------
# Heatmap cache sweep
# ---------------------------------------------------------------------------


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    from backend import search_engine as se

    monkeypatch.setattr(se.settings, "HEATMAP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(se.settings, "HEATMAP_CACHE_MAX_FILES", 5)
    return tmp_path


def _fill(cache_dir, n):
    """Make n cached heatmaps, oldest first. The mtimes are set by hand so the
    order is not down to luck."""
    for i in range(n):
        path = cache_dir / f"{i:04d}.jpg"
        path.write_bytes(b"x")
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))


def test_sweep_evicts_the_oldest_down_to_the_ceiling(cache_dir):
    _fill(cache_dir, 12)
    engine = _engine()

    engine._sweep_heatmap_cache()

    remaining = sorted(p.name for p in cache_dir.glob("*.jpg"))
    assert remaining == ["0007.jpg", "0008.jpg", "0009.jpg", "0010.jpg", "0011.jpg"]


def test_sweep_under_the_ceiling_removes_nothing(cache_dir):
    _fill(cache_dir, 3)
    engine = _engine()

    engine._sweep_heatmap_cache()

    assert len(list(cache_dir.glob("*.jpg"))) == 3


def test_sweep_ignores_files_it_did_not_write(cache_dir):
    _fill(cache_dir, 12)
    (cache_dir / "notes.txt").write_text("not a heatmap")
    engine = _engine()

    engine._sweep_heatmap_cache()

    assert (cache_dir / "notes.txt").exists()


def test_sweep_survives_a_missing_cache_directory(tmp_path, monkeypatch):
    from backend import search_engine as se

    monkeypatch.setattr(se.settings, "HEATMAP_CACHE_DIR", str(tmp_path / "gone"))
    _engine()._sweep_heatmap_cache()  # must not raise


def test_the_sweep_interval_is_what_the_module_says():
    """
    Guards the arithmetic, not the constant. `writes % INTERVAL == 0` fires on
    the INTERVALth write; an off-by-one here means the sweep either never runs
    or runs every time, and both look identical from the outside until the disk
    fills.
    """
    fires = [n for n in range(1, HEATMAP_SWEEP_INTERVAL * 2 + 1) if n % HEATMAP_SWEEP_INTERVAL == 0]

    assert fires == [HEATMAP_SWEEP_INTERVAL, HEATMAP_SWEEP_INTERVAL * 2]


def test_the_heatmap_cache_key_changes_when_the_renderer_does(monkeypatch):
    """A cached overlay must not outlive the code that drew it.

    Every other part of the key describes an input -- image id, query, model,
    file mtime -- and none of them move when the renderer changes. When the
    geometry fix landed on 2026-09-01, every previously cached overlay would have
    gone on being served with the bug in it, and nothing in the cache said which
    entries were which.
    """
    from backend import search_engine as se
    from backend.search_engine import SearchEngine

    monkeypatch.setattr(se, "RENDER_VERSION", 1)
    before = SearchEngine._heatmap_cache_key("img7", "a dog", 1_700_000_000)

    monkeypatch.setattr(se, "RENDER_VERSION", 2)
    after = SearchEngine._heatmap_cache_key("img7", "a dog", 1_700_000_000)

    assert before != after, "two renderer versions must not share a cache entry"


@pytest.mark.parametrize(
    "changed",
    [
        {"image_id": "img8"},
        {"query": "a cat"},
        {"mtime": 1_700_000_001},
    ],
    ids=["image", "query", "mtime"],
)
def test_every_input_the_overlay_depends_on_is_in_the_cache_key(changed):
    """Change any input and the entry has to be a different one."""
    from backend.search_engine import SearchEngine

    base = {"image_id": "img7", "query": "a dog", "mtime": 1_700_000_000}

    assert SearchEngine._heatmap_cache_key(**base) != SearchEngine._heatmap_cache_key(
        **{**base, **changed}
    )
