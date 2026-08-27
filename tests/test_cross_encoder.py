import numpy as np

from backend.models.cross_encoder import CrossEncoderReranker


class FakeEncoder:
    """Returns a fixed unit vector so ranking is deterministic."""

    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)

    def encode_text(self, text):
        return self.vector


class FakeCollection:
    def __init__(self, vectors_by_id):
        self.vectors_by_id = vectors_by_id

    def get(self, ids, include=None):
        present = [i for i in ids if i in self.vectors_by_id]
        return {"ids": present, "embeddings": [self.vectors_by_id[i] for i in present]}


CANDIDATES = np.array(
    [
        [1.0, 0.0, 0.0],  # a, points exactly the same way as the query
        [0.0, 1.0, 0.0],  # b, at right angles to it
        [0.7, 0.7, 0.0],  # c, half way between
    ],
    dtype=np.float32,
)
IDS = ["a", "b", "c"]


def test_defaults_to_exact_cosine_mode():
    reranker = CrossEncoderReranker(FakeEncoder([1, 0, 0]))
    assert reranker.mode == "exact-cosine"


def test_exact_cosine_orders_by_similarity():
    reranker = CrossEncoderReranker(FakeEncoder([1, 0, 0]))
    ranked = reranker.rerank_by_text("q", CANDIDATES, IDS, top_k=3)
    assert [r["id"] for r in ranked] == ["a", "c", "b"]
    assert ranked[0]["rerank_score"] > ranked[-1]["rerank_score"]


def test_top_k_truncates():
    reranker = CrossEncoderReranker(FakeEncoder([1, 0, 0]))
    assert len(reranker.rerank_by_text("q", CANDIDATES, IDS, top_k=2)) == 2


def test_rerank_by_image_uses_the_query_embedding():
    reranker = CrossEncoderReranker(FakeEncoder([1, 0, 0]))
    ranked = reranker.rerank_by_image(np.array([0.0, 1.0, 0.0], np.float32), CANDIDATES, IDS, 3)
    assert [r["id"] for r in ranked] == ["b", "c", "a"]


def test_vit_l14_mode_uses_the_rerank_space():
    """With a rerank collection present, ordering must come from ViT-L/14 vectors."""
    rerank_vectors = {
        "a": [0.0, 1.0, 0.0],
        "b": [1.0, 0.0, 0.0],  # best in the rerank space, worst in retrieval space
        "c": [0.6, 0.6, 0.0],
    }
    reranker = CrossEncoderReranker(
        retrieval_encoder=FakeEncoder([1, 0, 0]),
        rerank_encoder=FakeEncoder([1, 0, 0]),
        rerank_collection=FakeCollection(rerank_vectors),
    )
    assert reranker.mode == "vit-l14"
    ranked = reranker.rerank_by_text("q", CANDIDATES, IDS, top_k=3)
    assert [r["id"] for r in ranked] == ["b", "c", "a"]


def test_falls_back_when_rerank_vectors_are_incomplete():
    """A partially built rerank collection must not silently drop candidates."""
    reranker = CrossEncoderReranker(
        retrieval_encoder=FakeEncoder([1, 0, 0]),
        rerank_encoder=FakeEncoder([1, 0, 0]),
        rerank_collection=FakeCollection({"a": [0.0, 1.0, 0.0]}),
    )
    ranked = reranker.rerank_by_text("q", CANDIDATES, IDS, top_k=3)
    assert [r["id"] for r in ranked] == ["a", "c", "b"]  # exact-cosine ordering


def test_cosine_batch_normalises_unnormalised_input():
    scaled = CANDIDATES * 7.0
    reranker = CrossEncoderReranker(FakeEncoder([1, 0, 0]))
    a = reranker.rerank_by_text("q", CANDIDATES, IDS, 3)
    b = reranker.rerank_by_text("q", scaled, IDS, 3)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert np.isclose(a[0]["rerank_score"], b[0]["rerank_score"])
