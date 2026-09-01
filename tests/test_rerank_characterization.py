"""Tests that pin down how stage 2 maps its results back to metadata.

I wrote these before cleaning up that code, because nothing covered _rerank_text
or _rerank_image at all. The only tested path was _retrieval_order, which is the
one stage 2 does not use.

The tricky part is not the ranking. The reranker returns the ids in a new order,
but the metadata and the stage 1 scores are still in the old order, so everything
has to be looked up by id. Getting that wrong puts the right filenames next to the
wrong scores, which looks completely fine in a demo.

All of these pass against the old code too. That is the point: they lock in the
behaviour that already worked.
"""

import numpy as np
import pytest

from backend.config import settings
from backend.search_engine import SearchEngine


class StubReranker:
    """Returns whatever order the test gives it, so the reranked order can be made
    different from the retrieval order. That is the only case where a lookup by
    position instead of by id actually shows up.
    """

    def __init__(self, order: list[str], scores: dict[str, float] | None = None):
        self.order = order
        self.scores = scores or {}
        self.calls = []

    def _out(self, ids, top_k):
        ranked = [i for i in self.order if i in ids][:top_k]
        return [{"id": i, "rerank_score": self.scores.get(i, 0.5)} for i in ranked]

    def rerank_by_text(
        self, query, candidate_embeddings, candidate_ids, top_k=10, query_embedding=None
    ):
        self.calls.append(
            {
                "kind": "text",
                "query": query,
                "ids": list(candidate_ids),
                "top_k": top_k,
                "query_embedding_reused": query_embedding is not None,
            }
        )
        return self._out(candidate_ids, top_k)

    def rerank_by_image(self, query_image_embedding, candidate_embeddings, candidate_ids, top_k=10):
        self.calls.append({"kind": "image", "ids": list(candidate_ids), "top_k": top_k})
        return self._out(candidate_ids, top_k)


def _raw(n: int) -> dict:
    """
    A ChromaDB query result with n candidates in stage-1 order, best first.

    The distances go up with the index, so the stage 1 score of img{i} is
    1 - i/100. Every id gets its own value, which is how a test can show that the
    right score stayed with the right id.
    """
    return {
        "ids": [[f"img{i}" for i in range(n)]],
        "metadatas": [
            [{"filename": f"img{i}.jpg", "filepath": f"/corpus/img{i}.jpg"} for i in range(n)]
        ],
        "distances": [[i / 100 for i in range(n)]],
        "embeddings": [[[float(i), 0.0, 0.0, 1.0] for i in range(n)]],
    }


def _engine(reranker, skip_rerank=False) -> SearchEngine:
    """A SearchEngine with no models and no database, only the mapping code."""
    engine = SearchEngine.__new__(SearchEngine)
    engine.reranker = reranker
    engine.skip_rerank = skip_rerank
    return engine


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["_rerank_text", "_rerank_image"])
def test_results_follow_the_reranker_order_not_the_retrieval_order(method):
    order = ["img7", "img0", "img3", "img9", "img1"]
    engine = _engine(StubReranker(order))

    if method == "_rerank_text":
        out = engine._rerank_text("a dog", _raw(10), np.zeros(4), top_k=5)
    else:
        out = engine._rerank_image(np.zeros(4), _raw(10), top_k=5)

    assert [r.image_id for r in out] == order


# ---------------------------------------------------------------------------
# The id → metadata → score mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["_rerank_text", "_rerank_image"])
def test_each_result_keeps_its_own_metadata_and_stage_one_score(method):
    """
    The regression this guards against: pairing result k's metadata with
    candidate k's, so a reshuffle silently attaches the wrong filename.
    """
    order = ["img9", "img2", "img5"]
    scores = {"img9": 0.91, "img2": 0.82, "img5": 0.73}
    engine = _engine(StubReranker(order, scores))

    if method == "_rerank_text":
        out = engine._rerank_text("a dog", _raw(10), np.zeros(4), top_k=3)
    else:
        out = engine._rerank_image(np.zeros(4), _raw(10), top_k=3)

    by_id = {r.image_id: r for r in out}
    for image_id in order:
        index = int(image_id.removeprefix("img"))
        assert by_id[image_id].filename == f"{image_id}.jpg"
        assert by_id[image_id].filepath == f"/corpus/{image_id}.jpg"
        # Stage-1 similarity of that id, not of its position in the output.
        assert by_id[image_id].retrieval_score == pytest.approx(1 - index / 100)
        assert by_id[image_id].rerank_score == pytest.approx(scores[image_id])


@pytest.mark.parametrize("method", ["_rerank_text", "_rerank_image"])
def test_scores_are_rounded_to_four_places(method):
    engine = _engine(StubReranker(["img0"], {"img0": 0.123456789}))

    if method == "_rerank_text":
        out = engine._rerank_text("q", _raw(3), np.zeros(4), top_k=1)
    else:
        out = engine._rerank_image(np.zeros(4), _raw(3), top_k=1)

    assert out[0].rerank_score == 0.1235


@pytest.mark.parametrize("method", ["_rerank_text", "_rerank_image"])
def test_thumbnail_url_is_the_api_route(method):
    engine = _engine(StubReranker(["img1"]))

    if method == "_rerank_text":
        out = engine._rerank_text("q", _raw(3), np.zeros(4), top_k=1)
    else:
        out = engine._rerank_image(np.zeros(4), _raw(3), top_k=1)

    assert out[0].thumbnail_url == "/api/images/img1/thumbnail"


# ---------------------------------------------------------------------------
# top_k reaches the reranker
# ---------------------------------------------------------------------------


def test_text_rerank_forwards_the_effective_top_k():
    reranker = StubReranker([f"img{i}" for i in range(50)])
    engine = _engine(reranker)

    engine._rerank_text("a dog", _raw(50), np.zeros(4), top_k=7)

    assert reranker.calls[0]["top_k"] == 7


def test_image_rerank_forwards_the_effective_top_k():
    reranker = StubReranker([f"img{i}" for i in range(50)])
    engine = _engine(reranker)

    engine._rerank_image(np.zeros(4), _raw(50), top_k=7)

    assert reranker.calls[0]["top_k"] == 7


def test_omitted_top_k_becomes_the_configured_default():
    reranker = StubReranker([f"img{i}" for i in range(50)])
    engine = _engine(reranker)

    engine._rerank_text("a dog", _raw(50), np.zeros(4))

    assert reranker.calls[0]["top_k"] == settings.RERANK_TOP_K


def test_stage_2_cannot_return_more_than_stage_1_retrieved():
    """The invariant still holds; it is no longer enforced by re-clamping here.

    This used to assert that _rerank_text clamped top_k to
    settings.RETRIEVAL_TOP_K. That clamp had to go: once the pool became a
    per-request parameter, re-clamping against the global setting threw away the
    pool the caller had already resolved, so pool=200 with top_k=80 returned 50
    results and no error.

    The bound is real, but it belongs to the candidates in hand rather than to a
    setting. _effective_top_k enforces the request's pool at the entry point, and
    down here there are simply only so many candidates to order.
    """
    reranker = StubReranker([f"img{i}" for i in range(50)])
    engine = _engine(reranker)

    results = engine._rerank_text("a dog", _raw(50), np.zeros(4), top_k=10_000)

    assert len(results) == 50, "cannot order more candidates than exist"


def test_a_request_that_widened_its_pool_keeps_the_top_k_it_asked_for():
    """The regression the removed clamp caused, pinned at this level."""
    reranker = StubReranker([f"img{i}" for i in range(200)])
    engine = _engine(reranker)

    results = engine._rerank_text("a dog", _raw(200), np.zeros(4), top_k=80)

    assert len(results) == 80
    assert reranker.calls[0]["top_k"] == 80


# ---------------------------------------------------------------------------
# The query embedding is handed over rather than recomputed
# ---------------------------------------------------------------------------


def test_text_rerank_reuses_the_stage_one_query_embedding():
    """
    Re-encoding the query costs about as much as the whole retrieval stage, so
    the vector stage 1 already computed is passed down. If this stops happening,
    text search silently doubles its CLIP work.
    """
    reranker = StubReranker(["img0"])
    engine = _engine(reranker)

    engine._rerank_text("a dog", _raw(3), np.array([1.0, 0.0, 0.0, 0.0]), top_k=1)

    assert reranker.calls[0]["query_embedding_reused"] is True


def test_text_rerank_passes_the_query_string_through():
    reranker = StubReranker(["img0"])
    engine = _engine(reranker)

    engine._rerank_text("a dog on a couch", _raw(3), np.zeros(4), top_k=1)

    assert reranker.calls[0]["query"] == "a dog on a couch"


# ---------------------------------------------------------------------------
# Stage 2 disabled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["_rerank_text", "_rerank_image"])
def test_skip_rerank_falls_back_to_retrieval_order_without_calling_the_reranker(method):
    reranker = StubReranker(["img9", "img8"])
    engine = _engine(reranker, skip_rerank=True)

    if method == "_rerank_text":
        out = engine._rerank_text("a dog", _raw(10), np.zeros(4), top_k=4)
    else:
        out = engine._rerank_image(np.zeros(4), _raw(10), top_k=4)

    assert [r.image_id for r in out] == ["img0", "img1", "img2", "img3"]
    assert reranker.calls == [], "the reranker ran while stage 2 was disabled"


@pytest.mark.parametrize("method", ["_rerank_text", "_rerank_image"])
def test_skip_rerank_sets_rerank_score_equal_to_retrieval_score(method):
    """
    With stage 2 off there is no second opinion, so the two scores are the same
    number. The API still returns both fields, and a report that quoted them as
    independent would be wrong.
    """
    engine = _engine(StubReranker([]), skip_rerank=True)

    if method == "_rerank_text":
        out = engine._rerank_text("a dog", _raw(5), np.zeros(4), top_k=3)
    else:
        out = engine._rerank_image(np.zeros(4), _raw(5), top_k=3)

    for r in out:
        assert r.retrieval_score == r.rerank_score


# ---------------------------------------------------------------------------
# Fewer candidates than requested
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["_rerank_text", "_rerank_image"])
def test_a_short_candidate_pool_yields_what_exists(method):
    reranker = StubReranker([f"img{i}" for i in range(3)])
    engine = _engine(reranker)

    if method == "_rerank_text":
        out = engine._rerank_text("a dog", _raw(3), np.zeros(4), top_k=24)
    else:
        out = engine._rerank_image(np.zeros(4), _raw(3), top_k=24)

    assert len(out) == 3
