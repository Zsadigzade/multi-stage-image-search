import base64
import hashlib
import logging
import os
import time

from config import settings
from models.attention_viz import (
    RENDER_VERSION,
    generate_heatmap_base64,
    image_to_base64,
    is_informative,
)
from PIL import Image
from search_types import HeatmapResult

logger = logging.getLogger(__name__)

HEATMAP_SWEEP_INTERVAL = 50

NOT_LOCALISED = (
    "This query does not localise in this image: no region of it pushed the "
    "similarity score up. The picture is shown without an overlay rather than "
    "colouring in noise."
)


def cache_key(image_id: str, query: str, mtime: float) -> str:
    key = (
        f"{image_id}|{query or ''}|{settings.CLIP_RETRIEVAL_MODEL}"
        f"|{int(mtime)}|v{RENDER_VERSION}"
    )
    return hashlib.sha256(key.encode()).hexdigest()


class HeatmapService:
    def __init__(self, encoder, metrics=None):
        self.encoder = encoder
        self.metrics = metrics
        self.writes = 0

    def render(self, image_id: str, filepath: str, query: str) -> HeatmapResult:
        image = Image.open(filepath).convert("RGB")
        try:
            mtime = os.path.getmtime(filepath)
        except OSError:
            mtime = 0

        key_hash = cache_key(image_id, query, mtime)
        paths = {
            True: os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}.jpg"),
            False: os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}-flat.jpg"),
        }

        cached = self._read_cache(paths)
        if cached is not None:
            return cached

        t0 = time.time()
        attention = self._attention(image, query)
        localised = is_informative(attention)

        try:
            if localised:
                b64 = generate_heatmap_base64(
                    image, attention, model_name=settings.CLIP_RETRIEVAL_MODEL
                )
            else:
                b64 = image_to_base64(image)
        except Exception as exc:
            logger.error(f"Heatmap generation failed: {exc}")
            raise

        self._write_cache(paths[localised], b64)

        if self.metrics is not None:
            try:
                self.metrics.record_heatmap((time.time() - t0) * 1000)
            except Exception:
                logger.debug("Could not record the heatmap metric")

        return self._result(b64, localised)

    def _attention(self, image: Image.Image, query: str):
        if query and query.strip():
            try:
                return self.encoder.get_query_conditional_attention(image, query)
            except Exception as exc:
                logger.warning(f"Query-conditional attention failed ({exc}), using image attention")
        return self.encoder.get_image_attention(image)

    @staticmethod
    def _result(b64: str, localised: bool) -> HeatmapResult:
        return HeatmapResult(
            image_base64=b64,
            localised=localised,
            reason=None if localised else NOT_LOCALISED,
        )

    def _read_cache(self, paths: dict[bool, str]) -> HeatmapResult | None:
        for localised, path in paths.items():
            try:
                if os.path.isfile(path):
                    with open(path, "rb") as handle:
                        raw = handle.read()
                    return self._result(base64.b64encode(raw).decode("utf-8"), localised)
            except Exception:
                logger.debug("Heatmap cache read failed; regenerating")
        return None

    def _write_cache(self, path: str, b64: str) -> None:
        try:
            with open(path, "wb") as handle:
                handle.write(base64.b64decode(b64))
        except Exception:
            logger.debug("Failed to write the heatmap cache; continuing without caching")
            return

        self.writes += 1
        if self.writes % HEATMAP_SWEEP_INTERVAL == 0:
            self.sweep()

    @staticmethod
    def sweep() -> None:
        try:
            max_files = settings.HEATMAP_CACHE_MAX_FILES
            directory = settings.HEATMAP_CACHE_DIR
            files = [
                os.path.join(directory, name)
                for name in os.listdir(directory)
                if name.endswith(".jpg")
            ]
            if len(files) <= max_files:
                return
            for old in sorted(files, key=os.path.getmtime)[: len(files) - max_files]:
                try:
                    os.remove(old)
                except OSError:
                    pass
        except Exception:
            logger.debug("Heatmap cache eviction failed")
