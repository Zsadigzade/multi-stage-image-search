import asyncio
import os
import sys

import image_index
import numpy as np
import pytest
import ratelimit as ratelimit
from config import settings
from metrics import SearchMetrics
from query_refs import QueryRefs
from retrieval_engine import RetrievalEngine
from retrieval_types import UnknownImage

RETRIEVAL_TOP_K = 50


def _raw(n: int) -> dict:
    return {
        "ids": [[f"img{i}" for i in range(n)]],
        "metadatas": [[{"filename": f"img{i}.jpg", "filepath": ""} for i in range(n)]],
        "distances": [[i / 100 for i in range(n)]],
        "embeddings": [[[float(i), 0.0] for i in range(n)]],
    }


def test_drop_candidate_removes_only_the_named_id():
    out = image_index.drop_candidate(_raw(5), "img2")

    assert out["ids"][0] == ["img0", "img1", "img3", "img4"]


def test_drop_candidate_keeps_the_parallel_lists_aligned():
    out = image_index.drop_candidate(_raw(5), "img2")

    assert out["metadatas"][0] == [
        {"filename": "img0.jpg", "filepath": ""},
        {"filename": "img1.jpg", "filepath": ""},
        {"filename": "img3.jpg", "filepath": ""},
        {"filename": "img4.jpg", "filepath": ""},
    ]
    assert out["distances"][0] == [0.0, 0.01, 0.03, 0.04]
    assert out["embeddings"][0] == [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [4.0, 0.0]]


def test_drop_candidate_is_a_no_op_when_the_id_is_absent():
    out = image_index.drop_candidate(_raw(5), "not-a-candidate")

    assert out["ids"][0] == [f"img{i}" for i in range(5)]


class FakeCollection:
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
        raw = _raw(self.n)
        raw["ids"][0][0] = "query-image"
        raw["metadatas"][0][0] = {"filename": "query-image.jpg", "filepath": ""}
        return raw


class PassthroughReranker:
    def rerank_by_image(self, query_image_embedding, candidate_embeddings, candidate_ids, top_k=10):
        return [{"id": i, "rerank_score": 0.5} for i in candidate_ids[:top_k]]


class FakeDino:
    model_name = "facebook/dinov2-base"


def _engine(collection):
    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = collection
    engine.dino_encoder = FakeDino()
    engine.dino_collection = collection
    engine.image_space_reason = None
    engine.reranker = PassthroughReranker()
    engine.skip_rerank = False
    engine.metrics = SearchMetrics()
    engine.query_refs = QueryRefs()
    return engine


def test_unknown_id_raises_rather_than_returning_nothing():
    engine = _engine(FakeCollection(known=False))

    with pytest.raises(UnknownImage):
        asyncio.run(engine.retrieve_similar("no-such-image"))


def test_the_query_image_is_not_among_its_own_results():
    engine = _engine(FakeCollection())

    resp = asyncio.run(engine.retrieve_similar("query-image", top_k=10))

    assert "query-image" not in [r.image_id for r in resp.results]


def test_the_full_requested_count_survives_the_self_exclusion():
    collection = FakeCollection()
    engine = _engine(collection)

    resp = asyncio.run(engine.retrieve_similar("query-image", top_k=50))

    assert collection.requested_n == RETRIEVAL_TOP_K + 1
    assert len(resp.results) == 50


def test_similar_retrieval_records_its_own_mode():
    engine = _engine(FakeCollection())

    asyncio.run(engine.retrieve_similar("query-image", top_k=5))

    assert engine.metrics.modes["similar"] == 1
    assert len(engine.metrics.total_ms) == 1


def test_similar_retrieval_runs_no_clip_inference():
    engine = _engine(FakeCollection())
    assert not hasattr(engine, "retrieval_encoder")

    resp = asyncio.run(engine.retrieve_similar("query-image", top_k=3))

    assert len(resp.results) == 3


@pytest.fixture
def similar_engine(engine):
    from retrieval_types import RetrievalResponse, RetrievalResult

    calls = []

    async def retrieve_similar(image_id, top_k=None, pool=None):
        calls.append((image_id, top_k))
        if image_id == "missing":
            raise UnknownImage(image_id)
        n = top_k if top_k is not None else 24
        return RetrievalResponse(
            results=[
                RetrievalResult(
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

    engine.retrieve_similar = retrieve_similar
    engine.calls = calls
    return engine


def test_similar_returns_the_standard_retrieval_response(client, similar_engine):
    resp = client.get("/api/similar/abc123")

    assert resp.status_code == 200
    body = resp.json()
    assert {"results", "total_candidates", "retrieval_ms", "rerank_ms", "total_ms", "query"} <= set(
        body
    )


def test_similar_honours_top_k(client, similar_engine):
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
    body = client.get("/api/similar/abc123").json()

    assert body["query"] == "similar:abc123"


def test_similar_is_rate_limited_as_a_search_not_as_heavy_work():
    assert ratelimit.classify_path("/api/similar/abc123") == "search"


def test_there_is_only_one_retrieval_engine_module():
    import retrieval_types

    assert retrieval_types.UnknownImage is UnknownImage
    assert issubclass(UnknownImage, LookupError)
    assert "backend.retrieval_engine" not in sys.modules
    assert "backend.app" not in sys.modules


# Asserted through a request, not through app.routes. FastAPI 0.141 wraps an included
# router in one _IncludedRouter entry with no path, so the old introspection found no
# /api/similar route at all and failed in a clean install while the route worked.
@pytest.mark.skipif(
    not os.path.isfile(os.path.join(settings.FRONTEND_DIST, "index.html")),
    reason="the SPA is only mounted when frontend/dist is built",
)
def test_similar_is_answered_by_the_api_with_the_spa_mounted(client, similar_engine):
    resp = client.get("/api/similar/abc123")

    assert resp.status_code == 200
    assert "application/json" in resp.headers["content-type"]
    assert resp.json()["query"] == "similar:abc123"


def test_similar_engine_embedding_is_read_from_the_index(monkeypatch):
    """
    The stored vector is used as the query, never a fresh encode of the image.
    The spy sits on image_index.query, the one call every image path goes
    through, so it cannot be bypassed by resolving a different collection.
    """
    collection = FakeCollection()
    engine = _engine(collection)
    seen = {}

    original = image_index.query

    def spy(target, embedding, n):
        seen["embedding"] = np.asarray(embedding).tolist()
        return original(target, embedding, n)

    monkeypatch.setattr(image_index, "query", spy)

    asyncio.run(engine.retrieve_similar("query-image", top_k=3))

    assert seen["embedding"] == [1.0, 0.0]
