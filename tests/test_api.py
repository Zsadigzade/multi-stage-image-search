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


def test_metrics(client):
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    assert resp.json()["search"]["count"] == 1


def test_search_text(client):
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "a dog"
    assert len(body["results"]) == 1
    assert body["results"][0]["image_id"] == "dummy"


def test_search_image_upload(client, jpeg_bytes):
    resp = client.post(
        "/api/search/image", files={"file": ("test.jpg", jpeg_bytes, "image/jpeg")}
    )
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
