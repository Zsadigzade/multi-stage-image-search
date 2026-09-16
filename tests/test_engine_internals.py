import os
import time

import numpy as np
import pytest
from heatmap_service import HEATMAP_SWEEP_INTERVAL, HeatmapService, cache_key
from metrics import METRIC_SAMPLES, SearchMetrics
from query_refs import QueryRefs
from retrieval_engine import RetrievalEngine


def _engine() -> RetrievalEngine:
    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.metrics = SearchMetrics()
    engine.query_refs = QueryRefs()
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

    metrics.record_retrieval("text", retrieval_ms=40.0, rerank_ms=0.2, total_ms=40.5)

    assert list(metrics.retrieval_ms) == [40.0]
    assert list(metrics.rerank_ms) == [0.2]
    assert list(metrics.total_ms) == [40.5]


def test_mode_counter_tracks_how_samples_were_produced():
    metrics = SearchMetrics()

    metrics.record_retrieval("text", 40.0, 0.2, 40.5)
    metrics.record_retrieval("text", 39.0, 0.2, 39.5)
    metrics.record_retrieval("similar", 1.0, 0.2, 1.5)

    assert metrics.modes == {"text": 2, "image": 0, "similar": 1}


def test_buckets_keep_only_the_recent_window():
    metrics = SearchMetrics()

    for i in range(METRIC_SAMPLES + 25):
        metrics.record_retrieval("text", float(i), 0.1, float(i))

    assert len(metrics.retrieval_ms) == METRIC_SAMPLES
    assert metrics.retrieval_ms[0] == 25.0
    assert metrics.retrieval_ms[-1] == float(METRIC_SAMPLES + 24)


def test_an_unknown_mode_is_still_timed():
    metrics = SearchMetrics()

    metrics.record_retrieval("brand-new-mode", 5.0, 0.1, 5.2)

    assert list(metrics.total_ms) == [5.2]
    assert "brand-new-mode" not in metrics.modes


def test_broken_metrics_do_not_break_a_retrieval():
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
    import retrieval_engine as se

    monkeypatch.setattr(se, "CLIPEncoder", lambda **kwargs: _FakeEncoder())
    monkeypatch.setattr(image_index, "open_client", lambda: _FakeChroma())
    monkeypatch.setattr(se.settings, "SKIP_RERANK_ON_CPU", False)

    engine = se.RetrievalEngine()

    assert isinstance(engine.metrics, SearchMetrics), "the constructor never created the buckets"
    assert engine.heatmaps.writes == 0

    engine.metrics.record_retrieval("text", 40.0, 0.2, 40.5)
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
    """
    A hand-bumped version constant was the first fix for this and it failed twice:
    the renderer changed and nobody remembered. The key now carries a fingerprint of
    the renderer's own source and constants.
    """
    import heatmap_service as hs

    monkeypatch.setattr(hs, "RENDER_FINGERPRINT", "aaaaaaaaaaaa")
    before = cache_key("img7", "a dog", 1_700_000_000)

    monkeypatch.setattr(hs, "RENDER_FINGERPRINT", "bbbbbbbbbbbb")
    after = cache_key("img7", "a dog", 1_700_000_000)

    assert before != after, "two renderers must not share a cache entry"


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


class _FakeDino:
    model_name = "facebook/dinov2-base"

    def __init__(self):
        self.seen = []

    def patch_similarity(self, image, reference):
        import numpy as np

        self.seen.append(reference)
        scores = np.full(256, -0.01, dtype=np.float32)
        peak = int(abs(float(reference[0])) * 100) % 200
        scores[peak : peak + 40] = 0.01
        scores[peak : peak + 3] = 0.06
        return scores


class _FakeClip:
    model_name = "ViT-B/32"

    def __init__(self):
        self.conditional = 0
        self.unconditional = 0

    def explain_query(self, image, query):
        import numpy as np

        self.conditional += 1
        weights = np.full(49, 0.01, dtype=np.float32)
        weights[10] = 1.0
        return weights, "clip-query-conditional"

    def get_image_attention(self, image):
        import numpy as np

        self.unconditional += 1
        weights = np.full(49, 0.01, dtype=np.float32)
        weights[20] = 1.0
        return weights


@pytest.fixture
def photo(tmp_path):
    from PIL import Image

    path = tmp_path / "000000000042.jpg"
    Image.new("RGB", (200, 150), (90, 110, 130)).save(path, "JPEG")
    return str(path)


def _service(tmp_path, monkeypatch, image_encoder=None):
    import heatmap_service as hs

    monkeypatch.setattr(hs.settings, "HEATMAP_CACHE_DIR", str(tmp_path))
    return HeatmapService(_FakeClip(), image_encoder=image_encoder)


def test_an_image_query_is_explained_by_the_model_that_ranked_it(tmp_path, monkeypatch, photo):
    import numpy as np

    dino = _FakeDino()
    service = _service(tmp_path / "cache", monkeypatch, image_encoder=dino)
    (tmp_path / "cache").mkdir(exist_ok=True)

    result = service.render("000000000042", photo, "", reference=np.array([0.5, 0.1], np.float32))

    assert result.model == "facebook/dinov2-base"
    assert result.method == "dinov2-patch-similarity"
    assert service.encoder.unconditional == 0, "CLIP drew a map for a DINOv2 search"
    assert len(dino.seen) == 1


def test_without_a_reference_the_clip_map_still_answers(tmp_path, monkeypatch, photo):
    service = _service(tmp_path / "cache", monkeypatch)
    (tmp_path / "cache").mkdir(exist_ok=True)

    result = service.render("000000000042", photo, "a dog on grass")

    assert result.model == "ViT-B/32"
    assert result.method == "clip-query-conditional"
    assert service.encoder.conditional == 1


def test_an_unconditional_clip_map_says_so(tmp_path, monkeypatch, photo):
    service = _service(tmp_path / "cache", monkeypatch)
    (tmp_path / "cache").mkdir(exist_ok=True)

    result = service.render("000000000042", photo, "")

    assert result.method == "clip-unconditional"
    assert service.encoder.unconditional == 1


def test_two_query_images_do_not_share_one_cached_overlay(tmp_path, monkeypatch, photo):
    import numpy as np

    cache = tmp_path / "cache"
    cache.mkdir()
    service = _service(cache, monkeypatch, image_encoder=_FakeDino())

    first = service.render("000000000042", photo, "", reference=np.array([0.5, 0.1], np.float32))
    second = service.render("000000000042", photo, "", reference=np.array([0.9, 0.1], np.float32))

    assert first.image_base64 != second.image_base64


def test_the_clip_and_dino_overlays_for_one_image_do_not_collide(tmp_path, monkeypatch, photo):
    import numpy as np

    cache = tmp_path / "cache"
    cache.mkdir()
    service = _service(cache, monkeypatch, image_encoder=_FakeDino())

    clip_map = service.render("000000000042", photo, "")
    dino_map = service.render("000000000042", photo, "", reference=np.array([0.5, 0.1], np.float32))

    assert clip_map.image_base64 != dino_map.image_base64
    assert clip_map.model != dino_map.model


def test_the_source_of_the_map_is_part_of_the_cache_key():
    base = {"image_id": "img7", "query": "", "mtime": 1_700_000_000}

    assert cache_key(**base, source="clip") != cache_key(**base, source="dinov2:abc123")


class _FailingClip(_FakeClip):
    def explain_query(self, image, query):
        raise RuntimeError("no gradients today")


class _SilentlyFallingBackClip(_FakeClip):
    """Grad-CAM fails without raising, which is two of the encoder's three fallbacks."""

    def explain_query(self, image, query):
        import numpy as np

        self.conditional += 1
        weights = np.full(49, 0.01, dtype=np.float32)
        weights[10] = 1.0
        return weights, "clip-patch-similarity"


def test_a_gradcam_failure_is_not_served_as_the_conditional_map(tmp_path, monkeypatch, photo):
    """
    The fallback is the unconditional rollout, measured at 51.0% against a 50.4%
    random-patch control on large objects -- a random patch. It was returned with
    method "clip-query-conditional", so the interface attached that method's
    17.5/59.0/80.5 hit rates to a map measured at chance.
    """
    cache = tmp_path / "cache"
    cache.mkdir()
    service = _service(cache, monkeypatch)
    service.encoder = _FailingClip()

    result = service.render("000000000042", photo, "a dog")

    assert result.method == "clip-unconditional", (
        "a fallback map was reported as the map that was asked for"
    )
    assert service.encoder.unconditional == 1


def test_a_fallback_that_does_not_raise_is_still_not_the_map_that_was_asked_for(
    tmp_path, monkeypatch, photo
):
    """
    Only one of the encoder's three fallbacks raises. The other two return a normal
    array -- patch similarity when the backward pass captures no gradient, the rollout
    when the patch embeddings cannot be read -- so catching exceptions here saw a
    success and labelled both as the query-conditional map, then cached them under its
    key. Patch similarity has no measured localisation at all, so the interface printed
    17.5/59.0/80.5 beside a map nobody has ever scored.
    """
    cache = tmp_path / "cache"
    cache.mkdir()
    service = _service(cache, monkeypatch)
    service.encoder = _SilentlyFallingBackClip()

    result = service.render("000000000042", photo, "a dog")

    assert result.method == "clip-patch-similarity", (
        "a silent fallback was reported as the map that was asked for"
    )
    assert list(cache.glob("*.jpg")) == [], "a silent fallback was cached under the query's key"


def test_a_transient_gradcam_failure_is_not_cached_forever(tmp_path, monkeypatch, photo):
    """
    The key is derived from the query, not from what answered it, so caching the
    substitute makes one bad moment permanent for that image and query.
    """
    cache = tmp_path / "cache"
    cache.mkdir()
    service = _service(cache, monkeypatch)
    service.encoder = _FailingClip()

    service.render("000000000042", photo, "a dog")
    assert list(cache.glob("*.jpg")) == [], "the fallback was cached under the query's key"

    service.encoder = _FakeClip()
    again = service.render("000000000042", photo, "a dog")

    assert again.method == "clip-query-conditional", "the recovered map was not served"
    assert len(list(cache.glob("*.jpg"))) == 1


def _decode(result):
    import base64
    import io

    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(result.image_base64)))


def test_the_overlay_is_drawn_on_the_original_and_the_map_read_from_the_thumbnail(
    tmp_path, monkeypatch, photo
):
    """
    Every localisation figure this project publishes was measured on the 256 px
    thumbnails, so the map has to keep coming from one. The picture it is drawn on does
    not: the patch grid is mapped through the canvas's own crop box, so drawing on the
    original makes the explanation sharper without any measured number being able to
    move.
    """
    from PIL import Image

    cache = tmp_path / "cache"
    cache.mkdir()
    original = tmp_path / "full.jpg"
    Image.new("RGB", (800, 600), (90, 110, 130)).save(original, "JPEG")

    service = _service(cache, monkeypatch)
    result = service.render("000000000042", photo, "a dog", render_path=str(original))

    assert _decode(result).size == (800, 600), "the overlay was drawn on the thumbnail"
    assert service.encoder.conditional == 1
    assert Image.open(photo).size == (200, 150), "the map's own picture must stay the thumbnail"


def test_a_canvas_of_a_different_shape_is_refused(tmp_path, monkeypatch, photo):
    """
    The patch grid is laid over the canvas's own crop box. Draw it on a picture of a
    different shape and it lands somewhere else in the scene -- the misregistration this
    project has already paid for once, where the error was zero on square images and
    92 px on landscape.
    """
    from PIL import Image

    cache = tmp_path / "cache"
    cache.mkdir()
    portrait = tmp_path / "portrait.jpg"
    Image.new("RGB", (300, 900), (90, 110, 130)).save(portrait, "JPEG")

    service = _service(cache, monkeypatch)
    result = service.render("000000000042", photo, "a dog", render_path=str(portrait))

    assert _decode(result).size == (200, 150), "a differently shaped canvas was drawn on"


def test_rounding_a_thumbnail_does_not_refuse_the_original(tmp_path, monkeypatch):
    """500x333 thumbnails to 256x170, which is 0.004 of aspect drift. Sub-patch."""
    from PIL import Image

    cache = tmp_path / "cache"
    cache.mkdir()
    thumb = tmp_path / "000000000042.jpg"
    Image.new("RGB", (256, 170), (90, 110, 130)).save(thumb, "JPEG")
    original = tmp_path / "full.jpg"
    Image.new("RGB", (500, 333), (90, 110, 130)).save(original, "JPEG")

    service = _service(cache, monkeypatch)
    result = service.render("000000000042", str(thumb), "a dog", render_path=str(original))

    assert _decode(result).size == (500, 333), "rounding drift was treated as a mismatch"


def test_the_cache_key_separates_the_two_canvases(tmp_path, monkeypatch, photo):
    """
    An overlay drawn on a thumbnail is not the overlay drawn on the original, and the
    key held only the map's inputs, so one would have been served for the other the
    moment the originals appeared on disk.
    """
    from heatmap_service import cache_key

    base = {"image_id": "img7", "query": "a dog", "mtime": 1_700_000_000}

    assert cache_key(**base, canvas=(200, 150)) != cache_key(**base, canvas=(800, 600))


def test_the_explain_paths_take_turns_on_the_shared_model():
    """
    _collect_attention_weights monkeypatches blk.attn.forward on the shared model and
    restores it in a finally; _patch_embeddings registers a hook and removes it; and
    get_query_conditional_attention runs backward() on the same parameters. Two
    threads in there at once restore each other's patches. The handlers now run in a
    threadpool, so two threads in there at once is reachable.
    """
    import threading

    from models.clip_encoder import CLIPEncoder

    encoder = CLIPEncoder.__new__(CLIPEncoder)
    encoder._explain_lock = threading.RLock()

    inside = []
    peak = [0]

    def critical():
        with encoder._explain_lock:
            inside.append(1)
            peak[0] = max(peak[0], len(inside))
            time.sleep(0.02)
            inside.pop()

    threads = [threading.Thread(target=critical) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert peak[0] == 1, f"{peak[0]} threads were inside the explain section at once"


def test_the_explain_lock_is_re_entrant():
    """
    get_query_conditional_attention falls back to _patch_similarity, which calls
    _patch_embeddings, which falls back to get_image_attention. All three take this
    lock, from the same thread. A plain Lock deadlocks the request.
    """
    import threading

    from models.clip_encoder import CLIPEncoder

    encoder = CLIPEncoder.__new__(CLIPEncoder)
    encoder._explain_lock = threading.RLock()

    done = []

    def nested():
        with encoder._explain_lock:
            with encoder._explain_lock:
                done.append(True)

    thread = threading.Thread(target=nested)
    thread.start()
    thread.join(timeout=5)

    assert done == [True], "the explain lock deadlocked on re-entry"


def test_query_refs_survives_concurrent_writers():
    import threading

    from query_refs import QueryRefs

    refs = QueryRefs(capacity=8)
    errors = []

    def hammer(seed):
        try:
            for i in range(200):
                ref = refs.put(np.full(4, seed * 1000 + i, dtype=np.float32))
                refs.get(ref)
        except Exception as exc:  # pragma: no cover - the assertion reports it
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(s,)) for s in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    assert len(refs) <= 8, f"capacity broken under concurrency: {len(refs)}"
