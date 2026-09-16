import io
import socket

import pytest
from fastapi import HTTPException
from image_intake import assert_fetchable_url
from PIL import Image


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
    engine.active_rerank_model = None
    engine.mode = "exact-cosine"

    body = client.get("/api/stats").json()

    assert body["rerank_model"] is None
    assert body["rerank_mode"] == "exact-cosine"


def test_stats_names_the_rerank_model_once_one_is_loaded(client, engine):
    engine.active_rerank_model = "ViT-L/14"
    engine.mode = "vit-l14"

    body = client.get("/api/stats").json()

    assert body["rerank_model"] == "ViT-L/14"
    assert body["rerank_mode"] == "vit-l14"


def test_stats_reports_how_heatmaps_are_made(client):
    body = client.get("/api/stats").json()

    from models.clip_encoder import GRADCAM_DEPTH

    text = body["heatmap"]["text"]

    assert text["model"] == "ViT-B/32"
    assert text["method"] == "gradient x activation"
    assert text["depth_fraction"] == GRADCAM_DEPTH
    assert text["patch_grid"] == [7, 7]
    assert text["conditioned_on"] == "text query"


def test_stats_reports_the_image_map_separately_from_the_text_one(client):
    body = client.get("/api/stats").json()

    assert body["heatmap"]["image"] != body["heatmap"]["text"], (
        "one heatmap entry cannot describe two different maps"
    )


def test_the_image_map_is_never_reported_as_conditioned_on_text(client):
    image = client.get("/api/stats").json()["heatmap"]["image"]

    assert image["conditioned_on"] in (None, "query image")


def test_the_image_map_reports_its_own_localisation_not_the_text_maps(client):
    body = client.get("/api/stats").json()["heatmap"]
    image, text = body["image"]["localisation"], body["text"]["localisation"]

    assert image is not None, "the image map has been measured; report it"
    assert image != text, "the image map must never quote the text map's figures"
    assert "DINO_SALIENCY_PROTOCOL" in image["protocol"]


def test_every_image_localisation_figure_carries_its_control(client):
    localisation = client.get("/api/stats").json()["heatmap"]["image"]["localisation"]

    for stratum, row in localisation["strata"].items():
        assert "control" in row, f"{stratum} reports a hit rate with no control"
        assert row["hit_rate"] > row["control"], stratum


def test_stats_reports_localisation_with_its_control(client):
    import routes.system

    body = client.get("/api/stats").json()
    localisation = body["heatmap"]["text"]["localisation"]

    assert localisation == routes.system.HEATMAP_LOCALISATION
    if localisation is not None:
        for stratum, row in localisation["strata"].items():
            assert "control" in row, f"{stratum} reports a hit rate with no control"
            assert row["hit_rate"] > row["control"], stratum


def test_metrics_reports_each_stage_separately(client):
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    body = resp.json()

    assert set(body) >= {"retrieval", "rerank", "total", "heatmap", "modes"}
    assert body["retrieval"]["count"] == 4
    assert body["rerank"]["count"] == 4
    assert body["modes"] == {"text": 3, "image": 1, "similar": 0}


def test_metrics_percentiles_are_observed_values(client):
    body = client.get("/api/metrics").json()

    assert body["retrieval"]["p50_ms"] == 38.0
    assert body["retrieval"]["p95_ms"] == 41.0


def test_metrics_empty_bucket_reports_no_percentiles(client):
    body = client.get("/api/metrics").json()

    assert body["heatmap"] == {"count": 0, "p50_ms": None, "p95_ms": None}


def test_metrics_mean_is_gone(client):
    body = client.get("/api/metrics").json()

    assert "avg_ms" not in body["retrieval"]
    assert "search" not in body


def test_retrieve_text(client):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "a dog"
    assert len(body["results"]) == 1
    assert body["results"][0]["image_id"] == "dummy"


def test_retrieve_image_upload(client, jpeg_bytes):
    resp = client.post(
        "/api/retrieve/image", files={"file": ("test.jpg", jpeg_bytes, "image/jpeg")}
    )
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 1


def test_upload_does_not_mutate_index(client, engine, jpeg_bytes):
    client.post("/api/retrieve/image", files={"file": ("test.jpg", jpeg_bytes, "image/jpeg")})
    assert engine.added_images == []


def test_upload_rejects_non_image(client):
    resp = client.post(
        "/api/retrieve/image", files={"file": ("bad.jpg", b"not an image", "image/jpeg")}
    )
    assert resp.status_code == 400


def test_upload_rejects_empty(client):
    resp = client.post("/api/retrieve/image", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert resp.status_code == 400


def test_upload_rejects_oversized(client, monkeypatch):
    import app as appmod

    monkeypatch.setattr(appmod.settings, "MAX_IMAGE_UPLOAD_MB", 0)
    img = Image.new("RGB", (64, 64))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    resp = client.post(
        "/api/retrieve/image", files={"file": ("big.jpg", buf.getvalue(), "image/jpeg")}
    )
    assert resp.status_code == 413


def test_heatmap_endpoint(client):
    resp = client.get("/api/images/dummy/heatmap", params={"query": "cat"})
    assert resp.status_code == 200
    assert "heatmap_base64" in resp.json()


def test_heatmap_says_whether_it_localised_anything(client):
    body = client.get("/api/images/dummy/heatmap", params={"query": "cat"}).json()

    assert body["localised"] is True
    assert body["reason"] is None


def test_a_map_that_localises_nothing_returns_the_plain_image_and_says_so(client, engine):
    from heatmap_service import NOT_LOCALISED
    from retrieval_types import HeatmapResult

    engine.get_heatmap = lambda image_id, query, query_ref=None: HeatmapResult(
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
    import engine_state

    engine_state.set_engine(None)
    resp = client.post("/api/retrieve/text", json={"query": "x"})
    assert resp.status_code == 503


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/photo.jpg",
        "http://localhost:8000/photo.jpg",
        "http://192.168.1.10/photo.jpg",
        "http://10.0.0.5/photo.jpg",
        "http://169.254.169.254/latest/meta-data/",
        # Carrier-grade NAT space: not "private" to ipaddress, but not public either,
        # and where some clouds put their metadata service.
        "http://100.100.100.200/latest/meta-data/",
        "http://100.64.0.1/photo.jpg",
    ],
)
def test_url_fetch_blocks_internal_addresses(url):
    with pytest.raises(HTTPException) as excinfo:
        assert_fetchable_url(url)
    assert excinfo.value.status_code == 400


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/a.jpg", "notaurl"])
def test_url_fetch_blocks_non_http_schemes(url):
    with pytest.raises(HTTPException) as excinfo:
        assert_fetchable_url(url)
    assert excinfo.value.status_code == 400


def test_image_endpoints_503_when_there_is_no_image_space(client, engine, jpeg_bytes):
    """
    Checked over real HTTP on purpose. The engine raising is one thing; the route
    turning that into a 503 that names the reason is a separate wire that a test
    double calling the engine directly would never touch.
    """
    from retrieval_types import ImageSpaceUnavailable

    reason = "'images_dinov2_b14' is not in the index"
    engine.active_image_model = None
    engine.image_space_reason = reason

    async def refuse(*args, **kwargs):
        raise ImageSpaceUnavailable(reason)

    engine.retrieve_image = refuse
    engine.retrieve_similar = refuse

    upload = client.post(
        "/api/retrieve/image",
        files={"file": ("q.jpg", jpeg_bytes, "image/jpeg")},
    )

    similar = client.get("/api/similar/img0")

    assert upload.status_code == 503
    assert similar.status_code == 503
    assert reason in upload.json()["detail"]
    assert reason in similar.json()["detail"]


def test_text_search_still_works_when_the_image_space_is_gone(client, engine):
    engine.active_image_model = None
    engine.image_space_reason = "no image space"

    assert client.post("/api/retrieve/text", json={"query": "a dog"}).status_code == 200


def test_no_image_is_decoded_and_no_url_is_fetched_once_the_space_is_gone(
    client, engine, monkeypatch, jpeg_bytes
):
    """
    The 503 has to come before intake. Decoding a 10 MB upload, or worse making
    an outbound request for an image URL, to answer a question that cannot
    succeed is work an unauthenticated caller can ask for for free.
    """
    import image_intake

    engine.active_image_model = None
    engine.image_space_reason = "no DINOv2 collection"

    touched = []
    monkeypatch.setattr(
        image_intake, "load_image_from_bytes", lambda data: touched.append("decode")
    )
    monkeypatch.setattr(image_intake, "fetch_image_bytes", lambda url: touched.append("fetch"))

    upload = client.post("/api/retrieve/image", files={"file": ("q.jpg", jpeg_bytes, "image/jpeg")})
    by_url = client.post("/api/retrieve/image_url", json={"url": "https://example.com/x.jpg"})

    assert upload.status_code == 503
    assert by_url.status_code == 503
    assert touched == [], "intake ran for a request that could never be answered"


def test_a_redirect_to_an_internal_address_is_refused():
    """
    The address check ran once, on the URL the caller supplied, and then urllib
    followed every redirect unchecked. A public host answering 302 to
    169.254.169.254 walked straight past it, which is the whole point of the check.
    """
    import urllib.request

    import image_intake

    handler = image_intake.ValidatingRedirectHandler()
    request = urllib.request.Request("http://example.com/a.jpg")

    with pytest.raises(HTTPException) as excinfo:
        handler.redirect_request(
            request, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/"
        )
    assert excinfo.value.status_code == 400
    assert "non-public" in excinfo.value.detail.lower()


def test_a_redirect_to_a_public_address_is_still_followed(monkeypatch):
    import urllib.request

    import image_intake

    monkeypatch.setattr(image_intake, "assert_fetchable_url", lambda url: None)
    handler = image_intake.ValidatingRedirectHandler()
    request = urllib.request.Request("http://example.com/a.jpg")

    followed = handler.redirect_request(request, None, 302, "Found", {}, "http://example.org/b.jpg")
    assert followed is not None


def test_the_hop_check_is_wired_into_the_fetcher():
    import image_intake

    assert any(
        isinstance(handler, image_intake.ValidatingRedirectHandler)
        for handler in image_intake.opener().handlers
    ), "fetch_image_bytes does not re-check the address of a redirect"


PUBLIC_IP = "93.184.216.34"


def _answers(*addresses):
    """A getaddrinfo that gives each call the next address, repeating the last."""
    calls = []

    def fake(host, port, *args, **kwargs):
        ip = addresses[min(len(calls), len(addresses) - 1)]
        calls.append((host, ip))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 80))]

    return fake, calls


def test_a_host_that_rebinds_to_an_internal_address_after_the_check_is_refused(monkeypatch):
    """
    The address was checked with one lookup and connected with another. A DNS server
    that answers a public address to the first and 127.0.0.1 to the second walked
    through the check: the only address ever validated was not the one connected to.
    """
    import image_intake

    fake, _ = _answers(PUBLIC_IP, "127.0.0.1")
    connected = []

    def record(address, *args, **kwargs):
        connected.append(address)
        raise ConnectionRefusedError("test stops here")

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.setattr(socket, "create_connection", record)

    with pytest.raises(HTTPException) as excinfo:
        image_intake.fetch_image_bytes("http://rebind.example/photo.jpg")

    assert excinfo.value.status_code == 400
    assert "non-public" in excinfo.value.detail.lower()
    assert connected == [], f"connected to {connected} after the address changed"


def test_the_fetch_connects_to_the_address_it_validated(monkeypatch):
    import image_intake

    fake, _ = _answers(PUBLIC_IP)
    connected = []

    def record(address, *args, **kwargs):
        connected.append(address)
        raise ConnectionRefusedError("test stops here")

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.setattr(socket, "create_connection", record)

    with pytest.raises(HTTPException):
        image_intake.fetch_image_bytes("http://photos.example/photo.jpg")

    assert connected and all(host == PUBLIC_IP for host, _ in connected), connected


def test_a_proxy_from_the_environment_cannot_carry_the_fetch_around_the_check(monkeypatch):
    import urllib.request

    import image_intake

    monkeypatch.setenv("HTTP_PROXY", "http://10.0.0.1:3128")
    proxies = [
        h for h in image_intake.opener().handlers if isinstance(h, urllib.request.ProxyHandler)
    ]

    assert all(not handler.proxies for handler in proxies)


@pytest.mark.parametrize("upstream", [401, 403, 404, 500, 503])
def test_an_error_from_the_remote_host_is_not_passed_off_as_this_servers(monkeypatch, upstream):
    """
    The remote host's status used to become this API's status. A 404 from the site
    hosting the image reached the interface as a 404, which it reads as "not in the
    index", and a remote 500 looked like this server failing.
    """
    import urllib.error

    import image_intake

    class Refusing:
        @staticmethod
        def open(url, timeout=None):
            raise urllib.error.HTTPError(url, upstream, "nope", {}, None)

    monkeypatch.setattr(image_intake, "assert_fetchable_url", lambda url: None)
    monkeypatch.setattr(image_intake, "opener", lambda: Refusing)

    with pytest.raises(HTTPException) as excinfo:
        image_intake.fetch_image_bytes("https://example.com/gone.jpg")

    assert excinfo.value.status_code == 422
    assert str(upstream) in excinfo.value.detail


def test_a_slow_drip_cannot_hold_the_fetch_open_forever(monkeypatch):
    """
    urllib's timeout= is per socket operation, not a deadline: any recv that returns
    a byte restarts it. A host dripping one chunk every 9 s therefore sat under
    FETCH_TIMEOUT_S = 10 indefinitely, and until this was moved off the event loop it
    held every other request with it.
    """
    import time

    import image_intake

    class Dripping:
        headers = {}

        def read(self, n):
            time.sleep(0.05)
            return b"x" * min(n, 1024)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeOpener:
        @staticmethod
        def open(*a, **k):
            return Dripping()

    monkeypatch.setattr(image_intake, "assert_fetchable_url", lambda url: None)
    monkeypatch.setattr(image_intake, "opener", lambda: FakeOpener)
    monkeypatch.setattr(image_intake, "FETCH_DEADLINE_S", 0.2)

    started = time.monotonic()
    with pytest.raises(HTTPException) as excinfo:
        image_intake.fetch_image_bytes("https://example.com/slow.jpg")

    assert excinfo.value.status_code == 504
    assert time.monotonic() - started < 5, "the deadline did not stop the read"


def test_the_url_fetch_does_not_run_on_the_event_loop():
    """
    One blocking fetch of an attacker-chosen host froze the whole single-worker
    server: /api/health went from 4 ms to 7.8 s behind a URL that answered in 8 s.
    """
    import inspect

    from routes import retrieval as retrieval_routes

    source = inspect.getsource(retrieval_routes.retrieve_image_url)
    assert "run_in_threadpool(image_intake.fetch_image_bytes" in source, (
        "the blocking fetch is back on the event loop"
    )


def test_an_oversized_upload_is_refused_from_its_header(client, engine, monkeypatch):
    """
    The limit lived inside load_image_from_bytes, so `await file.read()` had already
    materialised the whole body before anything checked its size. Same family as the
    URL fetcher that resolved and fetched before reaching the check that made the
    request impossible: refuse before you consume.
    """
    import image_intake

    consumed = []
    real = image_intake.load_image_from_bytes
    monkeypatch.setattr(
        image_intake,
        "load_image_from_bytes",
        lambda data: consumed.append(len(data)) or real(data),
    )

    resp = client.post(
        "/api/retrieve/image",
        files={"file": ("huge.jpg", b"x" * 32, "image/jpeg")},
        headers={"content-length": str(64 * 1024 * 1024)},
    )

    assert resp.status_code == 413
    assert consumed == [], "the body was read before the size was checked"


def test_a_declared_size_within_the_limit_is_still_accepted(client, engine, jpeg_bytes):
    resp = client.post(
        "/api/retrieve/image",
        files={"file": ("small.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
