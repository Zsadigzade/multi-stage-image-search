import os

import pytest
from heatmap_service import HEATMAP_SWEEP_INTERVAL, HeatmapService, cache_key
from metrics import METRIC_SAMPLES, SearchMetrics
from search_engine import SearchEngine


def _engine() -> SearchEngine:
    engine = SearchEngine.__new__(SearchEngine)
    engine.metrics = SearchMetrics()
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
    metrics = SearchMetrics()

    metrics.record_search("text", retrieval_ms=40.0, rerank_ms=0.2, total_ms=40.5)

    assert list(metrics.retrieval_ms) == [40.0]
    assert list(metrics.rerank_ms) == [0.2]
    assert list(metrics.total_ms) == [40.5]


def test_mode_counter_tracks_how_samples_were_produced():
    metrics = SearchMetrics()

    metrics.record_search("text", 40.0, 0.2, 40.5)
    metrics.record_search("text", 39.0, 0.2, 39.5)
    metrics.record_search("similar", 1.0, 0.2, 1.5)

    assert metrics.modes == {"text": 2, "image": 0, "similar": 1}


def test_buckets_keep_only_the_recent_window():
    metrics = SearchMetrics()

    for i in range(METRIC_SAMPLES + 25):
        metrics.record_search("text", float(i), 0.1, float(i))

    assert len(metrics.retrieval_ms) == METRIC_SAMPLES
    assert metrics.retrieval_ms[0] == 25.0
    assert metrics.retrieval_ms[-1] == float(METRIC_SAMPLES + 24)


def test_an_unknown_mode_is_still_timed():
    metrics = SearchMetrics()

    metrics.record_search("brand-new-mode", 5.0, 0.1, 5.2)

    assert list(metrics.total_ms) == [5.2]
    assert "brand-new-mode" not in metrics.modes


def test_broken_metrics_do_not_break_a_search():
    engine = _engine()
    engine.metrics = None

    raw = {
        "ids": [["img0"]],
        "metadatas": [[{"filename": "img0.jpg", "filepath": ""}]],
        "distances": [[0.1]],
    }
    response = engine._execute("text", lambda: raw, lambda r: engine._retrieval_order(r, 1))

    assert [r.image_id for r in response.results] == ["img0"]


def test_a_real_constructor_sets_up_the_metrics(monkeypatch):
    import image_index
    import search_engine as se

    monkeypatch.setattr(se, "CLIPEncoder", lambda **kwargs: _FakeEncoder())
    monkeypatch.setattr(image_index, "open_client", lambda: _FakeChroma())
    monkeypatch.setattr(se.settings, "SKIP_RERANK_ON_CPU", False)

    engine = se.SearchEngine()

    assert isinstance(engine.metrics, SearchMetrics), "the constructor never created the buckets"
    assert engine.heatmaps.writes == 0

    engine.metrics.record_search("text", 40.0, 0.2, 40.5)
    assert list(engine.metrics.total_ms) == [40.5]
    assert engine.metrics.modes["text"] == 1


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    import heatmap_service as hs

    monkeypatch.setattr(hs.settings, "HEATMAP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(hs.settings, "HEATMAP_CACHE_MAX_FILES", 5)
    return tmp_path


def _fill(cache_dir, n):
    for i in range(n):
        path = cache_dir / f"{i:04d}.jpg"
        path.write_bytes(b"x")
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))


def test_sweep_evicts_the_oldest_down_to_the_ceiling(cache_dir):
    _fill(cache_dir, 12)

    HeatmapService.sweep()

    remaining = sorted(p.name for p in cache_dir.glob("*.jpg"))
    assert remaining == ["0007.jpg", "0008.jpg", "0009.jpg", "0010.jpg", "0011.jpg"]


def test_sweep_under_the_ceiling_removes_nothing(cache_dir):
    _fill(cache_dir, 3)

    HeatmapService.sweep()

    assert len(list(cache_dir.glob("*.jpg"))) == 3


def test_sweep_ignores_files_it_did_not_write(cache_dir):
    _fill(cache_dir, 12)
    (cache_dir / "notes.txt").write_text("not a heatmap")

    HeatmapService.sweep()

    assert (cache_dir / "notes.txt").exists()


def test_sweep_survives_a_missing_cache_directory(tmp_path, monkeypatch):
    import heatmap_service as hs

    monkeypatch.setattr(hs.settings, "HEATMAP_CACHE_DIR", str(tmp_path / "gone"))
    HeatmapService.sweep()


def test_the_sweep_interval_is_what_the_module_says():
    fires = [n for n in range(1, HEATMAP_SWEEP_INTERVAL * 2 + 1) if n % HEATMAP_SWEEP_INTERVAL == 0]

    assert fires == [HEATMAP_SWEEP_INTERVAL, HEATMAP_SWEEP_INTERVAL * 2]


def test_the_heatmap_cache_key_changes_when_the_renderer_does(monkeypatch):
    import heatmap_service as hs

    monkeypatch.setattr(hs, "RENDER_VERSION", 1)
    before = cache_key("img7", "a dog", 1_700_000_000)

    monkeypatch.setattr(hs, "RENDER_VERSION", 2)
    after = cache_key("img7", "a dog", 1_700_000_000)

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
    base = {"image_id": "img7", "query": "a dog", "mtime": 1_700_000_000}

    assert cache_key(**base) != cache_key(**{**base, **changed})
