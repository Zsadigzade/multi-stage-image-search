"""Tests for top_k, the number of results the caller asks for.

top_k was in the request schema from the start and did nothing. The endpoint
called search_text(body.query) and the engine used the global RERANK_TOP_K, so
asking for 25 results gave 10 and no error at all. These tests check it now works
in all three search modes.

top_k comes from the user on a public URL, so the limits matter as much as the
normal case.
"""

import io

import pytest

import backend.app as appmod
from backend.app import MAX_TOP_K, settings


def test_the_schema_ceiling_equals_the_behavioural_ceiling():
    """The number the schema accepts must be the number the engine will return.

    MAX_TOP_K used to be the literal 50, which agreed with the default pool by
    coincidence. _effective_top_k clamps against settings.RETRIEVAL_TOP_K, so a
    smaller configured pool left the schema still accepting top_k=50 while the
    endpoint answered 200 with fewer results than were asked for -- no 422, no
    warning. That is the original top_k defect in a second place: a parameter the
    schema accepts and the behaviour quietly ignores.
    """
    from backend.search_engine import SearchEngine

    assert MAX_TOP_K == settings.RETRIEVAL_TOP_K
    assert SearchEngine._effective_top_k(MAX_TOP_K) == MAX_TOP_K


def test_a_request_at_the_ceiling_is_not_silently_truncated(client, counting_engine):
    """Asking for exactly the ceiling returns exactly the ceiling."""
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": MAX_TOP_K})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == MAX_TOP_K


@pytest.mark.parametrize(
    "path,call",
    [
        ("text", lambda c: c.post("/api/search/text", json={"query": "a dog", "top_k": 30})),
        ("similar", lambda c: c.get("/api/similar/img0", params={"top_k": 30})),
    ],
)
def test_a_top_k_above_the_pool_is_refused_not_truncated(
    client, counting_engine, monkeypatch, path, call
):
    """A shrunk pool must produce a 422, never a 200 carrying fewer results.

    This is the failure the import-time schema bound cannot catch: it is fixed
    when app.py loads, so a pool changed afterwards leaves it accepting requests
    the engine will silently clamp.
    """
    monkeypatch.setattr(settings, "RETRIEVAL_TOP_K", 20)

    resp = call(client)

    assert resp.status_code == 422, f"{path} accepted a top_k the engine would clamp"
    assert "20" in resp.json()["detail"]


@pytest.fixture
def counting_engine(engine):
    """
    Records the top_k each search mode was called with, and returns that many
    results, so a test can distinguish "asked for N" from "received N".
    """
    from backend.search_engine import SearchResponse, SearchResult

    calls = []

    def _response(n):
        results = [
            SearchResult(
                image_id=f"img{i}",
                filename=f"img{i}.jpg",
                filepath="",
                retrieval_score=0.9 - i * 0.001,
                rerank_score=0.85 - i * 0.001,
                thumbnail_url=f"/media/thumbnails/img{i}.jpg",
            )
            for i in range(n)
        ]
        return SearchResponse(
            results=results,
            total_candidates=50,
            retrieval_ms=10,
            rerank_ms=1,
            total_ms=11,
        )

    async def search_text(query, top_k=None, pool=None):
        calls.append(("text", top_k))
        return _response(top_k if top_k is not None else settings.RERANK_TOP_K)

    async def search_image(image, top_k=None, pool=None):
        calls.append(("image", top_k))
        return _response(top_k if top_k is not None else settings.RERANK_TOP_K)

    engine.search_text = search_text
    engine.search_image = search_image
    engine.calls = calls
    return engine


@pytest.fixture
def jpeg_upload(jpeg_bytes):
    return {"file": ("probe.jpg", io.BytesIO(jpeg_bytes), "image/jpeg")}


# ---------------------------------------------------------------------------
# The parameter is actually honoured
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("requested", [1, 10, 24, 50])
def test_text_search_returns_the_requested_count(client, counting_engine, requested):
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": requested})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == requested
    assert counting_engine.calls == [("text", requested)]


def test_text_search_without_top_k_uses_the_configured_default(client, counting_engine):
    """
    Omitting the field must not mean zero results.

    The endpoint forwards None rather than substituting a number: the engine
    owns the default, so there is one place to change it and no way for the two
    layers to disagree about what "unspecified" means.
    """
    resp = client.post("/api/search/text", json={"query": "a dog"})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == settings.RERANK_TOP_K
    assert counting_engine.calls == [("text", None)]


def test_image_upload_search_honours_top_k(client, counting_engine, jpeg_upload):
    """
    Image search reads top_k from the query string, since the body is multipart.
    Without this the picker would work for text and quietly do nothing here.
    """
    resp = client.post("/api/search/image", files=jpeg_upload, params={"top_k": 24})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 24
    assert counting_engine.calls == [("image", 24)]


def test_image_url_search_honours_top_k(client, counting_engine, monkeypatch, jpeg_bytes):
    monkeypatch.setattr(appmod, "_assert_fetchable_url", lambda url: None)

    class FakeResponse:
        headers = {"Content-Length": str(len(jpeg_bytes))}

        def read(self, n):
            return jpeg_bytes

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(appmod.urllib.request, "urlopen", lambda *a, **k: FakeResponse())

    resp = client.post(
        "/api/search/image_url",
        json={"url": "https://example.com/x.jpg", "top_k": 24},
    )

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 24
    assert counting_engine.calls == [("image", 24)]


# ---------------------------------------------------------------------------
# Limits, since top_k comes straight from the caller
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, MAX_TOP_K + 1, 5000])
def test_out_of_range_top_k_is_rejected(client, counting_engine, bad):
    """
    Rejected rather than clamped: silently returning 50 for a request of 5 000
    is the kind of thing that gets discovered in production. A 422 says so.
    """
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": bad})

    assert resp.status_code == 422
    assert counting_engine.calls == [], "the engine ran despite invalid input"


def test_out_of_range_top_k_is_rejected_on_image_search(client, counting_engine, jpeg_upload):
    resp = client.post("/api/search/image", files=jpeg_upload, params={"top_k": 5000})

    assert resp.status_code == 422
    assert counting_engine.calls == []


def test_non_integer_top_k_is_rejected(client, counting_engine):
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": "all"})

    assert resp.status_code == 422
    assert counting_engine.calls == []


def test_max_top_k_matches_the_candidate_pool(client):
    """
    The ceiling exists because stage 1 retrieves RETRIEVAL_TOP_K candidates and
    stage 2 can only order what it was given. If someone raises one of these
    without the other, this test says so rather than letting the API promise
    more results than the pipeline can produce.
    """
    assert MAX_TOP_K <= settings.RETRIEVAL_TOP_K


# ---------------------------------------------------------------------------
# Engine-level truncation
# ---------------------------------------------------------------------------


def _fake_raw(n):
    """A ChromaDB query result with n candidates, best first."""
    return {
        "ids": [[f"img{i}" for i in range(n)]],
        "metadatas": [[{"filename": f"img{i}.jpg", "filepath": ""} for i in range(n)]],
        "distances": [[i * 0.001 for i in range(n)]],
        "embeddings": [[[0.0] * 4 for _ in range(n)]],
    }


def test_retrieval_order_truncates_to_the_requested_count():
    """
    The stage-2-disabled path. It used to slice to the global RERANK_TOP_K, so
    with reranking off the picker would have had no effect at all.
    """
    from backend.search_engine import SearchEngine

    engine = SearchEngine.__new__(SearchEngine)  # no models, no ChromaDB
    results = engine._retrieval_order(_fake_raw(50), top_k=24)

    assert len(results) == 24
    assert [r.image_id for r in results] == [f"img{i}" for i in range(24)]


def test_retrieval_order_cannot_exceed_the_candidates_it_was_given():
    """Asking for more than stage 1 retrieved yields what exists, not an error."""
    from backend.search_engine import SearchEngine

    engine = SearchEngine.__new__(SearchEngine)
    results = engine._retrieval_order(_fake_raw(12), top_k=50)

    assert len(results) == 12


def test_retrieval_order_defaults_to_the_configured_top_k():
    from backend.search_engine import SearchEngine

    engine = SearchEngine.__new__(SearchEngine)
    results = engine._retrieval_order(_fake_raw(50))

    assert len(results) == settings.RERANK_TOP_K


# ---------------------------------------------------------------------------
# The candidate pool
# ---------------------------------------------------------------------------
#
# The pool is the ceiling on everything downstream: stage 2 can only reorder what
# stage 1 fetched. Measured with exact search on this index, recall@50 is 89.4%
# and recall@100 is 96.0%, so widening buys 6.6 points of reachable ceiling for a
# few milliseconds. It is exposed per request, and the default is left alone,
# because every number in reports/ was measured at 50.


def test_the_default_pool_is_the_configured_one():
    """Widening must be something a caller asks for, never a quiet change.

    If the default moved, every accuracy table in reports/ would silently start
    describing a different pipeline than the one running.
    """
    from backend.search_engine import SearchEngine

    assert SearchEngine._effective_pool(None) == settings.RETRIEVAL_TOP_K


def test_the_pool_is_capped_at_the_point_the_ceiling_stops_moving():
    """Past 200 a wider pool costs latency and buys almost nothing: @200 98.7%,
    @500 99.7%. Offering more would be offering a worse trade."""
    from backend.search_engine import MAX_POOL, SearchEngine

    assert MAX_POOL == 200
    assert SearchEngine._effective_pool(10_000) == MAX_POOL
    assert SearchEngine._effective_pool(0) == 1


def test_a_wider_pool_raises_the_top_k_ceiling_with_it():
    """top_k is bounded by the pool, so widening one has to widen the other.

    Otherwise asking for pool=200 and top_k=100 would be refused for exceeding a
    50-candidate pool that this request is not using.
    """
    from backend.search_engine import SearchEngine

    assert SearchEngine._effective_top_k(100, pool=200) == 100
    assert SearchEngine._effective_top_k(100, pool=None) == settings.RETRIEVAL_TOP_K


def test_the_api_accepts_a_wider_pool_and_passes_it_down(client, counting_engine):
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": 80, "pool": 200})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 80


def test_a_top_k_above_the_requested_pool_is_still_refused(client, counting_engine):
    """Raising the pool moves the ceiling; it does not remove it."""
    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": 80, "pool": 60})

    assert resp.status_code == 422
    assert "60" in resp.json()["detail"]


def test_the_pool_has_its_own_upper_bound_in_the_schema(client, counting_engine):
    resp = client.post("/api/search/text", json={"query": "a dog", "pool": 5000})

    assert resp.status_code == 422


def test_a_wide_pool_actually_returns_the_results_it_promised(client, counting_engine):
    """Regression: pool=200 with top_k=80 came back with 50 results and no error.

    The endpoint validated against the request's pool and the engine retrieved
    200 candidates, but _rerank_text and _retrieval_order each re-clamped top_k
    against the global settings.RETRIEVAL_TOP_K, throwing away the pool the
    caller had asked for. Caught over real HTTP, not by the suite -- the test
    doubles never reach those helpers.
    """
    from backend.search_engine import SearchEngine

    assert SearchEngine._default_top_k(80) == 80, "the inner helpers must not re-clamp"
    assert SearchEngine._default_top_k(None) == settings.RERANK_TOP_K

    resp = client.post("/api/search/text", json={"query": "a dog", "top_k": 80, "pool": 200})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 80


def test_the_inner_helpers_never_return_more_than_the_candidates_they_hold():
    """The real bound downstream is what is in hand, and the slice enforces it."""
    from backend.search_engine import SearchEngine

    engine = SearchEngine.__new__(SearchEngine)

    assert len(engine._retrieval_order(_fake_raw(12), top_k=80)) == 12
