import io

import image_intake
import pytest
from api_schemas import MAX_TOP_K
from config import settings


def test_the_schema_ceiling_equals_the_behavioural_ceiling():
    from retrieval_engine import RetrievalEngine

    assert MAX_TOP_K == settings.RETRIEVAL_TOP_K
    assert RetrievalEngine._effective_top_k(MAX_TOP_K) == MAX_TOP_K


def test_a_request_at_the_ceiling_is_not_silently_truncated(client, counting_engine):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": MAX_TOP_K})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == MAX_TOP_K


@pytest.mark.parametrize(
    "path,call",
    [
        ("text", lambda c: c.post("/api/retrieve/text", json={"query": "a dog", "top_k": 30})),
        ("similar", lambda c: c.get("/api/similar/img0", params={"top_k": 30})),
    ],
)
def test_a_top_k_above_the_pool_is_refused_not_truncated(
    client, counting_engine, monkeypatch, path, call
):
    monkeypatch.setattr(settings, "RETRIEVAL_TOP_K", 20)

    resp = call(client)

    assert resp.status_code == 422, f"{path} accepted a top_k the engine would clamp"
    assert "20" in resp.json()["detail"]


@pytest.fixture
def counting_engine(engine):
    from retrieval_types import RetrievalResponse, RetrievalResult

    calls = []
    pools = []

    def _response(n):
        results = [
            RetrievalResult(
                image_id=f"img{i}",
                filename=f"img{i}.jpg",
                filepath="",
                retrieval_score=0.9 - i * 0.001,
                rerank_score=0.85 - i * 0.001,
                thumbnail_url=f"/media/thumbnails/img{i}.jpg",
            )
            for i in range(n)
        ]
        return RetrievalResponse(
            results=results,
            total_candidates=50,
            retrieval_ms=10,
            rerank_ms=1,
            total_ms=11,
        )

    async def retrieve_text(query, top_k=None, pool=None):
        calls.append(("text", top_k))
        pools.append(("text", pool))
        return _response(top_k if top_k is not None else settings.RERANK_TOP_K)

    async def retrieve_image(image, top_k=None, pool=None):
        calls.append(("image", top_k))
        pools.append(("image", pool))
        return _response(top_k if top_k is not None else settings.RERANK_TOP_K)

    engine.retrieve_text = retrieve_text
    engine.retrieve_image = retrieve_image
    engine.calls = calls
    engine.pools = pools
    return engine


@pytest.fixture
def jpeg_upload(jpeg_bytes):
    return {"file": ("probe.jpg", io.BytesIO(jpeg_bytes), "image/jpeg")}


@pytest.mark.parametrize("requested", [1, 10, 24, 50])
def test_text_retrieval_returns_the_requested_count(client, counting_engine, requested):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": requested})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == requested
    assert counting_engine.calls == [("text", requested)]


def test_text_retrieval_without_top_k_uses_the_configured_default(client, counting_engine):
    resp = client.post("/api/retrieve/text", json={"query": "a dog"})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == settings.RERANK_TOP_K
    assert counting_engine.calls == [("text", None)]


def test_image_upload_retrieval_honours_top_k(client, counting_engine, jpeg_upload):
    resp = client.post("/api/retrieve/image", files=jpeg_upload, params={"top_k": 24})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 24
    assert counting_engine.calls == [("image", 24)]


def test_image_url_retrieval_honours_top_k(client, counting_engine, monkeypatch, jpeg_bytes):
    monkeypatch.setattr(image_intake, "assert_fetchable_url", lambda url: None)

    class FakeResponse:
        headers = {"Content-Length": str(len(jpeg_bytes))}
        sent = False

        def read(self, n):
            # A real socket returns b"" at EOF. fetch_image_bytes now reads in
            # chunks against a total deadline instead of one read(max_bytes + 1),
            # so a double that never ends the stream is a double that never ends.
            if self.sent:
                return b""
            self.sent = True
            return jpeg_bytes

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakeOpener:
        @staticmethod
        def open(*a, **k):
            return FakeResponse()

    monkeypatch.setattr(image_intake, "opener", lambda: FakeOpener)

    resp = client.post(
        "/api/retrieve/image_url",
        json={"url": "https://example.com/x.jpg", "top_k": 24},
    )

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 24
    assert counting_engine.calls == [("image", 24)]


@pytest.mark.parametrize("bad", [0, -1, MAX_TOP_K + 1, 5000])
def test_out_of_range_top_k_is_rejected(client, counting_engine, bad):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": bad})

    assert resp.status_code == 422
    assert counting_engine.calls == [], "the engine ran despite invalid input"


def test_out_of_range_top_k_is_rejected_on_image_retrieval(client, counting_engine, jpeg_upload):
    resp = client.post("/api/retrieve/image", files=jpeg_upload, params={"top_k": 5000})

    assert resp.status_code == 422
    assert counting_engine.calls == []


def test_non_integer_top_k_is_rejected(client, counting_engine):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": "all"})

    assert resp.status_code == 422
    assert counting_engine.calls == []


def test_max_top_k_matches_the_candidate_pool(client):
    assert MAX_TOP_K <= settings.RETRIEVAL_TOP_K


def _fake_raw(n):
    return {
        "ids": [[f"img{i}" for i in range(n)]],
        "metadatas": [[{"filename": f"img{i}.jpg", "filepath": ""} for i in range(n)]],
        "distances": [[i * 0.001 for i in range(n)]],
        "embeddings": [[[0.0] * 4 for _ in range(n)]],
    }


def test_retrieval_order_truncates_to_the_requested_count():
    from retrieval_engine import RetrievalEngine

    engine = RetrievalEngine.__new__(RetrievalEngine)
    results = engine._retrieval_order(_fake_raw(50), top_k=24)

    assert len(results) == 24
    assert [r.image_id for r in results] == [f"img{i}" for i in range(24)]


def test_retrieval_order_cannot_exceed_the_candidates_it_was_given():
    from retrieval_engine import RetrievalEngine

    engine = RetrievalEngine.__new__(RetrievalEngine)
    results = engine._retrieval_order(_fake_raw(12), top_k=50)

    assert len(results) == 12


def test_retrieval_order_takes_the_top_k_its_caller_resolved():
    from retrieval_engine import RetrievalEngine

    engine = RetrievalEngine.__new__(RetrievalEngine)
    results = engine._retrieval_order(_fake_raw(50), RetrievalEngine._effective_top_k(None))

    assert len(results) == settings.RERANK_TOP_K


def test_the_default_pool_is_the_configured_one():
    from retrieval_engine import RetrievalEngine

    assert RetrievalEngine._effective_pool(None) == settings.RETRIEVAL_TOP_K


def test_the_pool_is_capped_at_the_point_the_ceiling_stops_moving():
    from retrieval_engine import MAX_POOL, RetrievalEngine

    assert MAX_POOL == 200
    assert RetrievalEngine._effective_pool(10_000) == MAX_POOL
    assert RetrievalEngine._effective_pool(0) == 1


def test_a_wider_pool_raises_the_top_k_ceiling_with_it():
    from retrieval_engine import RetrievalEngine

    assert RetrievalEngine._effective_top_k(100, pool=200) == 100
    assert RetrievalEngine._effective_top_k(100, pool=None) == settings.RETRIEVAL_TOP_K


def test_the_api_accepts_a_wider_pool_and_passes_it_down(client, counting_engine):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": 80, "pool": 200})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 80


def test_a_top_k_above_the_requested_pool_is_still_refused(client, counting_engine):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": 80, "pool": 60})

    assert resp.status_code == 422
    assert "60" in resp.json()["detail"]


def test_the_pool_has_its_own_upper_bound_in_the_schema(client, counting_engine):
    resp = client.post("/api/retrieve/text", json={"query": "a dog", "pool": 5000})

    assert resp.status_code == 422


def test_a_wide_pool_actually_returns_the_results_it_promised(client, counting_engine):
    from retrieval_engine import RetrievalEngine

    assert RetrievalEngine._effective_top_k(80, pool=200) == 80, "the entry point must not clamp"
    assert RetrievalEngine._effective_top_k(None) == settings.RERANK_TOP_K

    resp = client.post("/api/retrieve/text", json={"query": "a dog", "top_k": 80, "pool": 200})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 80


def test_the_inner_helpers_never_return_more_than_the_candidates_they_hold():
    from retrieval_engine import RetrievalEngine

    engine = RetrievalEngine.__new__(RetrievalEngine)

    assert len(engine._retrieval_order(_fake_raw(12), top_k=80)) == 12


def test_every_image_entry_point_forwards_the_pool_it_was_given(
    client, counting_engine, jpeg_upload, monkeypatch, jpeg_bytes
):
    """
    The upload endpoint accepted `pool`, documented it, and dropped it on the
    floor: it called the engine with top_k only. Three earlier bugs in this
    project had exactly that shape, so every image entry point is checked here
    rather than only the one that was broken.
    """

    class FakeResponse:
        headers = {"Content-Length": str(len(jpeg_bytes))}
        sent = False

        def read(self, n):
            # A real socket returns b"" at EOF. fetch_image_bytes now reads in
            # chunks against a total deadline instead of one read(max_bytes + 1),
            # so a double that never ends the stream is a double that never ends.
            if self.sent:
                return b""
            self.sent = True
            return jpeg_bytes

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(image_intake, "assert_fetchable_url", lambda url: None)

    class FakeOpener:
        @staticmethod
        def open(*a, **k):
            return FakeResponse()

    monkeypatch.setattr(image_intake, "opener", lambda: FakeOpener)

    client.post("/api/retrieve/image", files=jpeg_upload, params={"top_k": 80, "pool": 200})
    client.post(
        "/api/retrieve/image_url",
        json={"url": "https://example.com/x.jpg", "top_k": 80, "pool": 200},
    )

    assert counting_engine.pools == [("image", 200), ("image", 200)]
