import os

import pytest
from search_engine import HEATMAP_SWEEP_INTERVAL, METRIC_SAMPLES, SearchEngine


def _engine() -> SearchEngine:
    engine = SearchEngine.__new__(SearchEngine)
    engine.metrics = SearchEngine._new_metrics()
    engine._heatmap_writes = 0
    return engine


class _FakeEncoder:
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
    assert engine.metrics["retrieval_ms"][0] == 25.0
    assert engine.metrics["retrieval_ms"][-1] == float(METRIC_SAMPLES + 24)


def test_an_unknown_mode_is_still_timed():
    engine = _engine()

    engine._record_search("brand-new-mode", 5.0, 0.1, 5.2)

    assert list(engine.metrics["total_ms"]) == [5.2]
    assert "brand-new-mode" not in engine.metrics["modes"]


def test_a_broken_metrics_dict_does_not_break_a_search():
    engine = _engine()
    engine.metrics = None

    engine._record_search("text", 40.0, 0.2, 40.5)


def test_a_real_constructor_sets_up_the_metrics(monkeypatch):
    import search_engine as se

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

    engine._record_search("text", 40.0, 0.2, 40.5)
    assert list(engine.metrics["total_ms"]) == [40.5]
    assert engine.metrics["modes"]["text"] == 1


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    import search_engine as se

    monkeypatch.setattr(se.settings, "HEATMAP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(se.settings, "HEATMAP_CACHE_MAX_FILES", 5)
    return tmp_path


def _fill(cache_dir, n):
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
    import search_engine as se

    monkeypatch.setattr(se.settings, "HEATMAP_CACHE_DIR", str(tmp_path / "gone"))
    _engine()._sweep_heatmap_cache()


def test_the_sweep_interval_is_what_the_module_says():
    fires = [n for n in range(1, HEATMAP_SWEEP_INTERVAL * 2 + 1) if n % HEATMAP_SWEEP_INTERVAL == 0]

    assert fires == [HEATMAP_SWEEP_INTERVAL, HEATMAP_SWEEP_INTERVAL * 2]


def test_the_heatmap_cache_key_changes_when_the_renderer_does(monkeypatch):
    import search_engine as se
    from search_engine import SearchEngine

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
    from search_engine import SearchEngine

    base = {"image_id": "img7", "query": "a dog", "mtime": 1_700_000_000}

    assert SearchEngine._heatmap_cache_key(**base) != SearchEngine._heatmap_cache_key(
        **{**base, **changed}
    )
