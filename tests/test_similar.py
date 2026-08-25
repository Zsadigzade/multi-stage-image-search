"""
Tests for GET /api/similar/{image_id}.

Two things here are easy to get wrong and invisible when they are:

1. The query image is its own nearest neighbour. Drop it after truncating and a
   request for 50 quietly returns 49 — the same class of defect as `top_k` being
   accepted and discarded, which this repo has already shipped once.
2. A ChromaDB result is four parallel lists indexed by position. Filtering one
   without the others pairs each surviving id with its neighbour's score and
   metadata, which looks like plausible results and is not.
"""
import asyncio

import numpy as np
import pytest

import backend.app as appmod
import backend.ratelimit as ratelimit
from backend.search_engine import SearchEngine, UnknownImage

RETRIEVAL_TOP_K = 50


# ---------------------------------------------------------------------------
# Engine: candidate filtering
# ---------------------------------------------------------------------------


def _raw(n: int) -> dict:
    return {
        "ids": [[f"img{i}" for i in range(n)]],
        "metadatas": [[{"filename": f"img{i}.jpg", "filepath": ""} for i in range(n)]],
        "distances": [[i / 100 for i in range(n)]],
        "embeddings": [[[float(i), 0.0] for i in range(n)]],
    }


def test_drop_candidate_removes_only_the_named_id():
    out = SearchEngine._drop_candidate(_raw(5), "img2")

    assert out["ids"][0] == ["img0", "img1", "img3", "img4"]


def test_drop_candidate_keeps_the_parallel_lists_aligned():
    """
    The regression that matters: every list must lose the same position. If
    metadata survives while its distance does not, img3 inherits img4's score.
    """
    out = SearchEngine._drop_candidate(_raw(5), "img2")

    assert out["metadatas"][0] == [
        {"filename": "img0.jpg", "filepath": ""},
        {"filename": "img1.jpg", "filepath": ""},
        {"filename": "img3.jpg", "filepath": ""},
        {"filename": "img4.jpg", "filepath": ""},
    ]
    assert out["distances"][0] == [0.0, 0.01, 0.03, 0.04]
    assert out["embeddings"][0] == [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [4.0, 0.0]]


def test_drop_candidate_is_a_no_op_when_the_id_is_absent():
    """
    Possible in principle: the query image need not come back in its own top-N.
    Nothing should be removed, and nothing should raise.
    """
    out = SearchEngine._drop_candidate(_raw(5), "not-a-candidate")

    assert out["ids"][0] == [f"img{i}" for i in range(5)]


# ---------------------------------------------------------------------------
# Engine: search_similar
# ---------------------------------------------------------------------------


class FakeCollection:
    """Enough ChromaDB to exercise search_similar without a database."""

    def __init__(self, n=RETRIEVAL_TOP_K + 1, known=True):
        self.n = n
        self.known = known
        self.requested_n = None

    def get(self, ids, include=None):
        if not self.known:
            return {"ids": [], "embeddings": []}
        return {"ids": ids, "embeddings": [[1.0, 0.0]]}

    def count(self):
        return 5000

    def query(self, query_embeddings, n_results, include=None):
        self.requested_n = n_results
        # The query image comes back first, as it always does: cosine 1.0
        # against itself.
        raw = _raw(self.n)
        raw["ids"][0][0] = "query-image"
        raw["metadatas"][0][0] = {"filename": "query-image.jpg", "filepath": ""}
        return raw


class PassthroughReranker:
    def rerank_by_image(self, query_image_embedding, candidate_embeddings,
                        candidate_ids, top_k=10):
        return [{"id": i, "rerank_score": 0.5} for i in candidate_ids[:top_k]]


def _engine(collection):
    engine = SearchEngine.__new__(SearchEngine)
    engine.collection = collection
    engine.reranker = PassthroughReranker()
    engine.skip_rerank = False
    engine.metrics = SearchEngine._new_metrics()
    return engine


def test_unknown_id_raises_rather_than_returning_nothing():
    engine = _engine(FakeCollection(known=False))

    with pytest.raises(UnknownImage):
        asyncio.run(engine.search_similar("no-such-image"))


def test_the_query_image_is_not_among_its_own_results():
    engine = _engine(FakeCollection())

    resp = asyncio.run(engine.search_similar("query-image", top_k=10))

    assert "query-image" not in [r.image_id for r in resp.results]


def test_the_full_requested_count_survives_the_self_exclusion():
    """
    The reason the candidate pool is fetched one larger than usual. At the
    maximum top_k this is the difference between 50 results and 49.
    """
    collection = FakeCollection()
    engine = _engine(collection)

    resp = asyncio.run(engine.search_similar("query-image", top_k=50))

    assert collection.requested_n == RETRIEVAL_TOP_K + 1
    assert len(resp.results) == 50


def test_similar_search_records_its_own_mode():
    engine = _engine(FakeCollection())

    asyncio.run(engine.search_similar("query-image", top_k=5))

    assert engine.metrics["modes"]["similar"] == 1
    assert len(engine.metrics["total_ms"]) == 1


def test_similar_search_runs_no_clip_inference():
    """
    The whole justification for the endpoint. The engine has no encoder attribute
    at all here, so any attempt to encode would raise AttributeError.
    """
    engine = _engine(FakeCollection())
    assert not hasattr(engine, "retrieval_encoder")

    resp = asyncio.run(engine.search_similar("query-image", top_k=3))

    assert len(resp.results) == 3


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


@pytest.fixture
def similar_engine(engine):
    """DummyEngine plus a search_similar that records what it was asked for."""
    from backend.search_engine import SearchResponse, SearchResult

    calls = []

    async def search_similar(image_id, top_k=None):
        calls.append((image_id, top_k))
        if image_id == "missing":
            # appmod.UnknownImage, not the one imported at the top of this file.
            # See test_unknown_image_is_one_class_per_import_path below: app.py
            # runs with backend/ on sys.path, so `search_engine` and
            # `backend.search_engine` are two module objects holding two
            # unrelated classes of the same name.
            raise appmod.UnknownImage(image_id)
        n = top_k if top_k is not None else 24
        return SearchResponse(
            results=[
                SearchResult(
                    image_id=f"other{i}",
                    filename=f"other{i}.jpg",
                    filepath="",
                    retrieval_score=0.9,
                    rerank_score=0.8,
                    thumbnail_url=f"/media/thumbnails/other{i}.jpg",
                )
                for i in range(n)
            ],
            total_candidates=50,
            retrieval_ms=1.2,
            rerank_ms=0.2,
            total_ms=1.5,
        )

    engine.search_similar = search_similar
    engine.calls = calls
    return engine


def test_similar_returns_the_standard_search_response(client, similar_engine):
    resp = client.get("/api/similar/abc123")

    assert resp.status_code == 200
    body = resp.json()
    assert {"results", "total_candidates", "retrieval_ms", "rerank_ms",
            "total_ms", "query"} <= set(body)


def test_similar_honours_top_k(client, similar_engine):
    """Standing rule: a parameter in the schema is not a parameter in the
    behaviour until a test says the value reached the engine."""
    resp = client.get("/api/similar/abc123", params={"top_k": 12})

    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 12
    assert similar_engine.calls == [("abc123", 12)]


def test_similar_without_top_k_forwards_none(client, similar_engine):
    client.get("/api/similar/abc123")

    assert similar_engine.calls == [("abc123", None)]


@pytest.mark.parametrize("bad", [0, -1, 51, 5000])
def test_similar_rejects_out_of_range_top_k(client, similar_engine, bad):
    resp = client.get("/api/similar/abc123", params={"top_k": bad})

    assert resp.status_code == 422
    assert similar_engine.calls == [], "the engine ran despite invalid input"


def test_similar_404s_on_an_unknown_id(client, similar_engine):
    resp = client.get("/api/similar/missing")

    assert resp.status_code == 404


def test_similar_labels_the_query_machine_readably(client, similar_engine):
    """
    Not the filename. A filename in this field would be a claim that someone
    searched for that text, and the frontend feeds this field to the heatmap
    endpoint as a query.
    """
    body = client.get("/api/similar/abc123").json()

    assert body["query"] == "similar:abc123"


def test_similar_is_rate_limited_as_a_search_not_as_heavy_work():
    """
    Deliberate, not incidental. It is the cheapest endpoint in the app — one
    Chroma lookup, one Chroma query, zero model inference — so it belongs in the
    same class as text search rather than with uploads and heatmaps.
    """
    assert ratelimit.classify_path("/api/similar/abc123") == "search"


def test_unknown_image_is_one_class_per_import_path():
    """
    Documents a live hazard rather than asserting a design.

    app.py inserts backend/ onto sys.path and imports `search_engine`, while the
    tests import `backend.search_engine`. Python treats those as different
    modules, so `UnknownImage` is two classes and an `except` on the wrong one
    silently misses. The same footgun is already called out for ratelimit at the
    top of app.py.

    Production is consistent — the engine app.py catches for is the engine it
    constructed — but anything raising this exception from a `backend.`-prefixed
    import must use appmod's class.
    """
    assert appmod.UnknownImage.__name__ == UnknownImage.__name__
    assert issubclass(appmod.UnknownImage, LookupError)
    assert issubclass(UnknownImage, LookupError)


def test_similar_route_is_registered_before_the_spa_mount():
    """
    The SPA is mounted at "/" and matches everything. A new API route added
    below it would return index.html with a 200 — a failure that looks healthy.
    """
    paths = [getattr(r, "path", None) for r in appmod.app.routes]
    assert "/api/similar/{image_id}" in paths
    assert paths.index("/api/similar/{image_id}") < len(paths) - 1


def test_similar_engine_embedding_is_read_from_the_index(monkeypatch):
    """The stored vector is used as-is; nothing re-encodes the image."""
    collection = FakeCollection()
    engine = _engine(collection)
    seen = {}

    original = SearchEngine._chroma_query

    def spy(self, embedding, n):
        seen["embedding"] = np.asarray(embedding).tolist()
        return original(self, embedding, n)

    monkeypatch.setattr(SearchEngine, "_chroma_query", spy)

    asyncio.run(engine.search_similar("query-image", top_k=3))

    assert seen["embedding"] == [1.0, 0.0]
