import io

import pytest
from fastapi import HTTPException
from PIL import Image

from backend.app import _assert_fetchable_url


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["indexed_images"] == 1


def test_stats(client):
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieval_model"]
    assert "gpu_available" in body


def test_stats_reports_no_rerank_model_when_none_is_loaded(client, engine):
    """
    The field used to echo settings.CLIP_RERANK_MODEL, so /api/stats answered
    "ViT-L/14" on a process running with LOAD_RERANK_MODEL off and no
    images_vitl14 collection, so it claimed a feature the code did not have, and
    contradicting the report's own finding that stage 2 is not a reranker.

    A config value is a plan; a loaded model is a fact. This asserts the fact.
    """
    engine.active_rerank_model = None
    engine.mode = "exact-cosine"

    body = client.get("/api/stats").json()

    assert body["rerank_model"] is None
    assert body["rerank_mode"] == "exact-cosine"


def test_stats_names_the_rerank_model_once_one_is_loaded(client, engine):
    """The other half: when a model really is loaded, the field names it."""
    engine.active_rerank_model = "ViT-L/14"
    engine.mode = "vit-l14"

    body = client.get("/api/stats").json()

    assert body["rerank_model"] == "ViT-L/14"
    assert body["rerank_mode"] == "vit-l14"


def test_stats_reports_how_heatmaps_are_made(client):
    """
    The UI prints the method, the depth and the patch grid under every overlay.
    That is a claim about the method, so it is served from the same constants the
    method uses rather than hardcoded in the frontend, where it would keep
    asserting an old number after someone retuned GRADCAM_DEPTH.

    The method is named for what it computes. The saliency is gradient x
    activation summed over channels; channel-weighted Grad-CAM proper was
    implemented, measured against it under a pre-registered rule, and did not win
    (paired delta +0.8pp, CI [-3.5, +5.2]). Reporting "Grad-CAM" would name a
    method that is not running, which is the same error as reporting a configured
    model instead of the loaded one.
    """
    body = client.get("/api/stats").json()

    from backend.models.clip_encoder import GRADCAM_DEPTH

    assert body["heatmap"]["method"] == "gradient x activation"
    assert body["heatmap"]["depth_fraction"] == GRADCAM_DEPTH
    assert body["heatmap"]["patch_grid"] == [7, 7]  # ViT-B/32: 224/32
    assert body["heatmap"]["conditioned_on"] == "text query"


def test_stats_reports_localisation_with_its_control(client):
    """A hit rate without its control is not a claim anyone can check.

    17.5% on small objects is eleven times chance; 80.5% on large ones is 1.6
    times chance. Reported apart, the first reads as failure and the second as
    success, and the ordering is backwards.
    """
    import backend.app as appmod

    body = client.get("/api/stats").json()
    localisation = body["heatmap"]["localisation"]

    assert localisation == appmod.HEATMAP_LOCALISATION
    if localisation is not None:
        for stratum, row in localisation["strata"].items():
            assert "control" in row, f"{stratum} reports a hit rate with no control"
            assert row["hit_rate"] > row["control"], stratum


def test_metrics_reports_each_stage_separately(client):
    """
    The endpoint used to report one mean over whole-request times. Stage 1 costs
    ~40 ms and stage 2 ~0.2 ms; a single average states neither.
    """
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    body = resp.json()

    assert set(body) >= {"retrieval", "rerank", "total", "heatmap", "modes"}
    assert body["retrieval"]["count"] == 4
    assert body["rerank"]["count"] == 4
    assert body["modes"] == {"text": 3, "image": 1, "similar": 0}


def test_metrics_percentiles_are_observed_values(client):
    """
    Nearest-rank, not interpolated: every reported figure is a latency that was
    actually measured. Samples are [12.0, 38.0, 40.0, 41.0] sorted; p50 lands on
    index ceil(0.5*4)-1 = 1 and p95 on index ceil(0.95*4)-1 = 3.
    """
    body = client.get("/api/metrics").json()

    assert body["retrieval"]["p50_ms"] == 38.0
    assert body["retrieval"]["p95_ms"] == 41.0


def test_metrics_empty_bucket_reports_no_percentiles(client):
    """An empty bucket must say so rather than inventing a zero."""
    body = client.get("/api/metrics").json()

    assert body["heatmap"] == {"count": 0, "p50_ms": None, "p95_ms": None}


def test_metrics_mean_is_gone(client):
    """
    Removed on purpose. Nothing in frontend/ ever read it, and a mean latency is
    the one number this project's report must not quote.
    """
    body = client.get("/api/metrics").json()

    assert "avg_ms" not in body["retrieval"]
    assert "search" not in body


def test_search_text(client):
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "a dog"
    assert len(body["results"]) == 1
    assert body["results"][0]["image_id"] == "dummy"


def test_search_image_upload(client, jpeg_bytes):
    resp = client.post("/api/search/image", files={"file": ("test.jpg", jpeg_bytes, "image/jpeg")})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 1


def test_upload_does_not_mutate_index(client, engine, jpeg_bytes):
    """A query image must never be written into the searchable corpus."""
    client.post("/api/search/image", files={"file": ("test.jpg", jpeg_bytes, "image/jpeg")})
    assert engine.added_images == []


def test_upload_rejects_non_image(client):
    resp = client.post(
        "/api/search/image", files={"file": ("bad.jpg", b"not an image", "image/jpeg")}
    )
    assert resp.status_code == 400


def test_upload_rejects_empty(client):
    resp = client.post("/api/search/image", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert resp.status_code == 400


def test_upload_rejects_oversized(client, monkeypatch):
    import backend.app as appmod

    monkeypatch.setattr(appmod.settings, "MAX_IMAGE_UPLOAD_MB", 0)
    img = Image.new("RGB", (64, 64))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    resp = client.post(
        "/api/search/image", files={"file": ("big.jpg", buf.getvalue(), "image/jpeg")}
    )
    assert resp.status_code == 413


def test_heatmap_endpoint(client):
    resp = client.get("/api/images/dummy/heatmap", params={"query": "cat"})
    assert resp.status_code == 200
    assert "heatmap_base64" in resp.json()


def test_heatmap_says_whether_it_localised_anything(client):
    """The response has to carry the decision, not only the picture.

    A query matching no part of an image produces a saliency map with nothing
    positive in it. That used to be min-max normalised, which painted the least
    negative patch red and returned a confident, inverted overlay. The flag is how
    the caller knows to show the plain image instead.
    """
    body = client.get("/api/images/dummy/heatmap", params={"query": "cat"}).json()

    assert body["localised"] is True
    assert body["reason"] is None


def test_a_map_that_localises_nothing_returns_the_plain_image_and_says_so(client, engine):
    from backend.search_engine import NOT_LOCALISED, HeatmapResult

    engine.get_heatmap = lambda image_id, query: HeatmapResult(
        image_base64="abc", localised=False, reason=NOT_LOCALISED
    )

    body = client.get("/api/images/dummy/heatmap", params={"query": "zebra"}).json()

    assert body["localised"] is False
    assert "does not localise" in body["reason"]
    assert body["heatmap_base64"] == "abc"


def test_heatmap_requires_query(client):
    resp = client.get("/api/images/dummy/heatmap")
    assert resp.status_code == 422


def test_endpoints_503_without_engine(client):
    import backend.app as appmod

    appmod.engine = None
    resp = client.post("/api/search/text", json={"query": "x"})
    assert resp.status_code == 503


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/photo.jpg",
        "http://localhost:8000/photo.jpg",
        "http://192.168.1.10/photo.jpg",
        "http://10.0.0.5/photo.jpg",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata endpoint
    ],
)
def test_url_fetch_blocks_internal_addresses(url):
    """The URL-search endpoint must not be usable as an SSRF primitive."""
    with pytest.raises(HTTPException) as excinfo:
        _assert_fetchable_url(url)
    assert excinfo.value.status_code == 400


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/a.jpg", "notaurl"])
def test_url_fetch_blocks_non_http_schemes(url):
    with pytest.raises(HTTPException) as excinfo:
        _assert_fetchable_url(url)
    assert excinfo.value.status_code == 400
