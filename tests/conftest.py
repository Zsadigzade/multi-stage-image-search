import base64
import io

import app as appmod
import engine_state
import pytest
from fastapi.testclient import TestClient
from metrics import SearchMetrics
from PIL import Image
from retrieval_types import HeatmapResult, RetrievalResponse, RetrievalResult


def _seeded_metrics() -> SearchMetrics:
    metrics = SearchMetrics()
    metrics.retrieval_ms.extend([40.0, 12.0, 38.0, 41.0])
    metrics.rerank_ms.extend([0.2, 0.1, 0.3, 0.2])
    metrics.total_ms.extend([41.0, 12.5, 38.5, 41.5])
    metrics.modes.update({"text": 3, "image": 1, "similar": 0})
    return metrics


class DummyEngine:
    def __init__(self):
        self.metrics = _seeded_metrics()
        self.added_images = []
        self.active_rerank_model = None
        self.mode = "exact-cosine"
        self.active_image_model = "facebook/dinov2-base"
        self.image_space_reason = None
        self.heatmap_calls = []

    def get_index_size(self):
        return 1

    def active_rerank_model_name(self):
        return self.active_rerank_model

    def rerank_mode(self):
        return self.mode

    def active_image_model_name(self):
        return self.active_image_model

    def image_space(self):
        return "dinov2" if self.active_image_model else None

    def assert_image_space(self):
        if self.image_space() is None:
            from retrieval_types import ImageSpaceUnavailable

            raise ImageSpaceUnavailable(self.image_space_reason or "no image space")

    def add_image(self, path):
        self.added_images.append(path)
        return "added"

    def _response(self, ref=None):
        result = RetrievalResult(
            image_id="dummy",
            filename="dummy.jpg",
            filepath="",
            retrieval_score=0.9,
            rerank_score=0.85,
            thumbnail_url="/media/thumbnails/dummy.jpg",
        )
        return RetrievalResponse(
            results=[result],
            total_candidates=1,
            retrieval_ms=10,
            rerank_ms=5,
            total_ms=15,
            query_ref=ref,
        )

    async def retrieve_image(self, image, top_k=None, pool=None):
        return self._response(ref="queryref0001")

    async def retrieve_text(self, query, top_k=None, pool=None):
        return self._response()

    def get_heatmap(self, image_id, query, query_ref=None):
        self.heatmap_calls.append((image_id, query, query_ref))
        img = Image.new("RGB", (1, 1), color=(255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        drew_with_image = query_ref is not None and self.active_image_model is not None
        return HeatmapResult(
            image_base64=base64.b64encode(buf.getvalue()).decode("utf-8"),
            localised=True,
            method="dinov2-patch-similarity" if drew_with_image else "clip-query-conditional",
            model=self.active_image_model if drew_with_image else "ViT-B/32",
        )


@pytest.fixture(autouse=True)
def fresh_rate_limiter():
    appmod.ratelimit.reset()
    yield
    appmod.ratelimit.reset()


@pytest.fixture
def engine():
    dummy = DummyEngine()
    engine_state.set_engine(dummy)
    yield dummy
    engine_state.set_engine(None)


@pytest.fixture
def client(engine):
    return TestClient(appmod.app)


@pytest.fixture
def jpeg_bytes():
    img = Image.new("RGB", (64, 64), color=(123, 222, 100))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()
