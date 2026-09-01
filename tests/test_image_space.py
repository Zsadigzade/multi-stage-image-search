import asyncio

import numpy as np
import pytest
from search_engine import SearchEngine, UnknownImage

CLIP_DIM, DINO_DIM = 2, 3


class FakeCollection:
    """Enough ChromaDB to tell which of the two spaces was queried."""

    def __init__(self, dim, n=60, tag="clip"):
        self.dim = dim
        self.n = n
        self.tag = tag
        self.queried_with = None

    def count(self):
        return self.n

    def get(self, ids, include=None):
        return {"ids": list(ids), "embeddings": [[1.0] + [0.0] * (self.dim - 1)] * len(ids)}

    def query(self, query_embeddings, n_results, include=None):
        self.queried_with = list(query_embeddings[0])
        ids = [f"{self.tag}{i}" for i in range(min(n_results, self.n))]
        return {
            "ids": [ids],
            "metadatas": [[{"filename": f"{i}.jpg", "filepath": ""} for i in ids]],
            "distances": [[i / 100 for i in range(len(ids))]],
            "embeddings": [[[float(i)] + [0.0] * (self.dim - 1) for i in range(len(ids))]],
        }


class FakeDino:
    model_name = "facebook/dinov2-base"

    def __init__(self):
        self.encoded = 0

    def encode_image(self, image):
        self.encoded += 1
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


class PassthroughReranker:
    def rerank_by_image(self, query_image_embedding, candidate_embeddings, candidate_ids, top_k=10):
        return [{"id": i, "rerank_score": 0.5} for i in candidate_ids[:top_k]]


def _engine(with_dino):
    engine = SearchEngine.__new__(SearchEngine)
    engine.collection = FakeCollection(CLIP_DIM, tag="clip")
    engine.dino_collection = FakeCollection(DINO_DIM, tag="dino") if with_dino else None
    engine.dino_encoder = FakeDino() if with_dino else None
    engine.retrieval_encoder = FakeDino()
    engine.reranker = PassthroughReranker()
    engine.skip_rerank = False
    engine.metrics = SearchEngine._new_metrics()
    return engine


def test_without_dinov2_the_image_paths_stay_on_clip():
    engine = _engine(with_dino=False)

    asyncio.run(engine.search_similar("img0", top_k=3))

    assert engine.image_space() == "clip"
    assert engine.active_image_model_name() is None
    assert engine.collection.queried_with is not None


def test_with_dinov2_loaded_the_image_paths_query_the_second_space():
    """
    The check that matters. A second collection that is built, opened and then
    never queried looks identical from the outside to one that is doing the work,
    and /api/stats would still report the model as loaded.
    """
    engine = _engine(with_dino=True)

    resp = asyncio.run(engine.search_similar("img0", top_k=3))

    assert engine.dino_collection.queried_with is not None, "DINOv2 space was not queried"
    assert engine.collection.queried_with is None, "the CLIP space should not be touched"
    assert [r.image_id for r in resp.results] == ["dino0", "dino1", "dino2"]


def test_the_stored_query_vector_comes_from_the_space_being_searched():
    """
    search_similar reads an existing embedding rather than re-encoding. It has to
    read it from the collection it is about to query: a 512-D CLIP vector against
    a 768-D DINOv2 index is a dimension error at best and nonsense at worst.
    """
    engine = _engine(with_dino=True)

    asyncio.run(engine.search_similar("img0", top_k=3))

    assert len(engine.dino_collection.queried_with) == DINO_DIM


def test_an_uploaded_image_is_encoded_by_dinov2_not_clip():
    engine = _engine(with_dino=True)

    asyncio.run(engine.search_image(object(), top_k=3))

    assert engine.dino_encoder.encoded == 1
    assert engine.retrieval_encoder.encoded == 0
    assert engine.dino_collection.queried_with == [0.0, 1.0, 0.0]


def test_an_unknown_id_still_raises_when_the_second_space_is_active():
    engine = _engine(with_dino=True)
    engine.dino_collection.get = lambda ids, include=None: {"ids": [], "embeddings": []}

    with pytest.raises(UnknownImage):
        asyncio.run(engine.search_similar("no-such-image"))


def test_a_partial_second_space_is_refused_rather_than_half_used():
    """
    A DINOv2 collection holding fewer vectors than there are images would answer
    some image queries and silently miss others, and every accuracy number was
    measured over the whole corpus. Refusing it is the only honest option.
    """
    engine = SearchEngine.__new__(SearchEngine)
    engine.collection = FakeCollection(CLIP_DIM, n=5000)
    partial = FakeCollection(DINO_DIM, n=4999)

    class Client:
        def list_collections(self):
            return [type("C", (), {"name": "images_dinov2_b14"})()]

        def get_collection(self, name):
            return partial

    engine.chroma_client = Client()

    assert engine._get_dino_collection() is None
