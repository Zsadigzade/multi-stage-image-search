import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.app as appmod
from backend.search_engine import SearchResponse, SearchResult


class DummyEngine:
    """Stand-in for SearchEngine so API tests don't load 338MB of weights."""

    def __init__(self):
        # Deliberately uneven sample counts: a bucket with no samples and a
        # bucket with several are different code paths in /api/metrics.
        self.metrics = {
            "retrieval_ms": [40.0, 12.0, 38.0, 41.0],
            "rerank_ms": [0.2, 0.1, 0.3, 0.2],
            "total_ms": [41.0, 12.5, 38.5, 41.5],
            "heatmap_ms": [],
            "modes": {"text": 3, "image": 1, "similar": 0},
        }
        self.added_images = []
        # Mirrors the shipped configuration: stage 2 is exact cosine in the
        # retrieval space, so no rerank model is loaded. Tests that need the
        # other state set these two attributes.
        self.active_rerank_model = None
        self.mode = "exact-cosine"

    def get_index_size(self):
        return 1

    def active_rerank_model_name(self):
        return self.active_rerank_model

    def rerank_mode(self):
        return self.mode

    def add_image(self, path):
        self.added_images.append(path)
        return "added"

    def _response(self):
        result = SearchResult(
            image_id="dummy",
            filename="dummy.jpg",
            filepath="",
            retrieval_score=0.9,
            rerank_score=0.85,
            thumbnail_url="/media/thumbnails/dummy.jpg",
        )
        return SearchResponse(
            results=[result],
            total_candidates=1,
            retrieval_ms=10,
            rerank_ms=5,
            total_ms=15,
        )

    async def search_image(self, image, top_k=None, pool=None):
        return self._response()

    async def search_text(self, query, top_k=None, pool=None):
        return self._response()

    def get_heatmap(self, image_id, query):
        from backend.search_engine import HeatmapResult

        img = Image.new("RGB", (1, 1), color=(255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return HeatmapResult(
            image_base64=base64.b64encode(buf.getvalue()).decode("utf-8"),
            localised=True,
        )


@pytest.fixture(autouse=True)
def fresh_rate_limiter():
    """
    The limiter is a process-global singleton, so without this every test spends
    from the buckets the previous ones drained and the suite fails in an order-
    dependent way.
    """
    appmod.ratelimit.reset()
    yield
    appmod.ratelimit.reset()


@pytest.fixture
def engine():
    dummy = DummyEngine()
    appmod.engine = dummy
    yield dummy
    appmod.engine = None


@pytest.fixture
def client(engine):
    return TestClient(appmod.app)


@pytest.fixture
def jpeg_bytes():
    img = Image.new("RGB", (64, 64), color=(123, 222, 100))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()
