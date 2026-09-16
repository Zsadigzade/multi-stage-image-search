import asyncio

import image_index
import numpy as np
import pytest
from metrics import SearchMetrics
from query_refs import QueryRefs
from retrieval_engine import RetrievalEngine
from retrieval_types import ImageSpaceUnavailable, UnknownImage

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
    engine = RetrievalEngine.__new__(RetrievalEngine)
    engine.collection = FakeCollection(CLIP_DIM, tag="clip")
    engine.dino_collection = FakeCollection(DINO_DIM, tag="dino") if with_dino else None
    engine.dino_encoder = FakeDino() if with_dino else None
    engine.image_space_reason = None if with_dino else image_index.NO_DINO_COLLECTION
    engine.retrieval_encoder = FakeDino()
    engine.reranker = PassthroughReranker()
    engine.skip_rerank = False
    engine.metrics = SearchMetrics()
    engine.query_refs = QueryRefs()
    return engine


def test_without_dinov2_the_image_paths_refuse_rather_than_answer_from_clip():
    """
    CLIP no longer answers image queries. Falling back to it would return a
    ranking measured at P@10 72.2 % while /api/stats still named DINOv2, so the
    only honest outcome is a refusal that says why.
    """
    engine = _engine(with_dino=False)

    with pytest.raises(ImageSpaceUnavailable) as excinfo:
        asyncio.run(engine.retrieve_similar("img0", top_k=3))

    assert engine.image_space() is None
    assert engine.active_image_model_name() is None
    assert engine.collection.queried_with is None, "the CLIP space answered an image query"
    assert "images_dinov2_b14" in excinfo.value.reason


def test_an_uploaded_image_is_refused_too_when_there_is_no_image_space():
    engine = _engine(with_dino=False)

    with pytest.raises(ImageSpaceUnavailable):
        asyncio.run(engine.retrieve_image(object(), top_k=3))

    assert engine.retrieval_encoder.encoded == 0


def test_with_dinov2_loaded_the_image_paths_query_the_second_space():
    """
    The check that matters. A second collection that is built, opened and then
    never queried looks identical from the outside to one that is doing the work,
    and /api/stats would still report the model as loaded.
    """
    engine = _engine(with_dino=True)

    resp = asyncio.run(engine.retrieve_similar("img0", top_k=3))

    assert engine.dino_collection.queried_with is not None, "DINOv2 space was not queried"
    assert engine.collection.queried_with is None, "the CLIP space should not be touched"
    assert [r.image_id for r in resp.results] == ["dino0", "dino1", "dino2"]


def test_the_stored_query_vector_comes_from_the_space_being_searched():
    """
    retrieve_similar reads an existing embedding rather than re-encoding. It has to
    read it from the collection it is about to query: a 512-D CLIP vector against
    a 768-D DINOv2 index is a dimension error at best and nonsense at worst.
    """
    engine = _engine(with_dino=True)

    asyncio.run(engine.retrieve_similar("img0", top_k=3))

    assert len(engine.dino_collection.queried_with) == DINO_DIM


def test_an_uploaded_image_is_encoded_by_dinov2_not_clip():
    engine = _engine(with_dino=True)

    asyncio.run(engine.retrieve_image(object(), top_k=3))

    assert engine.dino_encoder.encoded == 1
    assert engine.retrieval_encoder.encoded == 0
    assert engine.dino_collection.queried_with == [0.0, 1.0, 0.0]


def test_an_unknown_id_still_raises_when_the_second_space_is_active():
    engine = _engine(with_dino=True)
    engine.dino_collection.get = lambda ids, include=None: {"ids": [], "embeddings": []}

    with pytest.raises(UnknownImage):
        asyncio.run(engine.retrieve_similar("no-such-image"))


def test_a_partial_second_space_is_refused_rather_than_half_used():
    """
    A DINOv2 collection holding fewer vectors than there are images would answer
    some image queries and silently miss others, and every accuracy number was
    measured over the whole corpus. Refusing it is the only honest option.
    """
    partial = FakeCollection(DINO_DIM, n=4999)

    class Client:
        def list_collections(self):
            return [type("C", (), {"name": "images_dinov2_b14"})()]

        def get_collection(self, name):
            return partial

    collection, reason = image_index.open_dino_collection(Client(), expected_count=5000)

    assert collection is None
    assert "4999" in reason and "5000" in reason


def test_stats_does_not_describe_an_image_map_that_cannot_be_made(client, engine):
    """
    With no image space loaded every image query answers 503, so no image heatmap
    exists. /api/stats used to describe one anyway -- model ViT-B/32, method "clip
    attention" -- naming a map in the one state where it cannot be produced.
    """
    engine.active_image_model = None
    engine.image_space_reason = "LOAD_DINOV2 is off, so no image space was loaded."

    image = client.get("/api/stats").json()["heatmap"]["image"]

    assert image["model"] is None
    assert image["method"] is None
    assert image["patch_grid"] is None
    assert "LOAD_DINOV2" in image["unavailable"]
