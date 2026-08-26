"""
Tests for the caller-chosen result count.

`top_k` was in the request schema from the beginning and was silently ignored:
the endpoint called `search_text(body.query)` and the engine used the global
`RERANK_TOP_K`, so a caller asking for 25 results got 10 and no error. These
tests pin the parameter to actual behaviour, in all three search modes.

Because `top_k` is now caller-controlled input on a public URL, the bounds
matter as much as the happy path.
"""

import io

import pytest

import backend.app as appmod
from backend.app import settings

MAX_TOP_K = 50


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

    async def search_text(query, top_k=None):
        calls.append(("text", top_k))
        return _response(top_k if top_k is not None else settings.RERANK_TOP_K)

    async def search_image(image, top_k=None):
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
# Bounds — top_k is caller-controlled input on a public URL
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
