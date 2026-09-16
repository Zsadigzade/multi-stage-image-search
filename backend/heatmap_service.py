import base64
import hashlib
import logging
import os
import threading
import time

import numpy as np
from config import settings
from models.attention_viz import (
    RENDER_FINGERPRINT,
    generate_heatmap_base64,
    geometry_for,
    image_to_base64,
    is_informative,
)
from PIL import Image
from retrieval_types import (
    CLIP_PATCH_SIMILARITY,
    CLIP_QUERY_CONDITIONAL,
    CLIP_UNCONDITIONAL,
    HeatmapResult,
)

logger = logging.getLogger(__name__)

HEATMAP_SWEEP_INTERVAL = 50

# Thumbnailing rounds to whole pixels, so a 500x333 original becomes a 256x170 thumbnail
# and the two aspect ratios differ by 0.004. Anything of that order is sub-patch drift;
# anything larger means the two files are not the same picture.
ASPECT_TOLERANCE = 0.01

CLIP_CONDITIONAL = CLIP_QUERY_CONDITIONAL
DINO_PATCH_SIMILARITY = "dinov2-patch-similarity"

# The three CLIP maps and the one DINOv2 map, so a caller can tell which of them it is
# looking at without matching strings.
METHODS = (CLIP_QUERY_CONDITIONAL, CLIP_PATCH_SIMILARITY, CLIP_UNCONDITIONAL, DINO_PATCH_SIMILARITY)

NOT_LOCALISED = (
    "This query does not localise in this image: no region of it pushed the "
    "similarity score up. The picture is shown without an overlay rather than "
    "colouring in noise."
)


# A thumbnail and an original are the same picture at different resolutions, and an
# overlay drawn on one is not the overlay drawn on the other. The fingerprint covers the
# renderer's source; the canvas is an input, so it belongs in the key beside the others.
def cache_key(
    image_id: str,
    query: str,
    mtime: float,
    source: str = "clip",
    canvas: tuple[int, int] | None = None,
) -> str:
    key = f"{image_id}|{query or ''}|{source}|{int(mtime)}|{canvas or ''}|r{RENDER_FINGERPRINT}"
    return hashlib.sha256(key.encode()).hexdigest()


def reference_source(reference: np.ndarray) -> str:
    digest = hashlib.sha256(np.asarray(reference, dtype=np.float32).tobytes()).hexdigest()
    return f"dinov2:{digest[:16]}"


class HeatmapService:
    def __init__(self, encoder, metrics=None, image_encoder=None):
        self.encoder = encoder
        self.image_encoder = image_encoder
        self.metrics = metrics
        self.writes = 0
        # A counter increment is a read and a write, and _write_cache now runs in
        # a worker thread rather than one call at a time on the event loop.
        self._writes_lock = threading.Lock()

    def render(
        self,
        image_id: str,
        filepath: str,
        query: str,
        reference: np.ndarray | None = None,
        render_path: str | None = None,
    ) -> HeatmapResult:
        image = Image.open(filepath).convert("RGB")
        canvas = self._canvas(image, filepath, render_path)
        try:
            mtime = os.path.getmtime(filepath)
        except OSError:
            mtime = 0

        encoder, method, source = self._plan(query, reference)
        model = encoder.model_name
        geometry = geometry_for(model)

        key_hash = cache_key(image_id, query, mtime, source, canvas.size)
        paths = {
            True: os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}.jpg"),
            False: os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}-flat.jpg"),
        }

        cached = self._read_cache(paths, method, model)
        if cached is not None:
            return cached

        t0 = time.time()
        attention, drawn_by = self._attention(image, query, method, reference)
        localised = is_informative(attention)

        try:
            if localised:
                b64 = generate_heatmap_base64(canvas, attention, geometry)
            else:
                b64 = image_to_base64(canvas)
        except Exception as exc:
            logger.error(f"Heatmap generation failed: {exc}")
            raise

        if drawn_by == method:
            self._write_cache(paths[localised], b64)
        else:
            # A fallback is not the map that was asked for, and caching it under the
            # asked-for key makes a transient failure permanent: every later request
            # for this image and query would be served the substitute, labelled as the
            # original, with no way to tell. Serve it once, labelled honestly, and let
            # the next request try again.
            logger.warning("Serving a %s map in place of %s; not caching it", drawn_by, method)

        if self.metrics is not None:
            try:
                self.metrics.record_heatmap((time.time() - t0) * 1000)
            except Exception:
                logger.debug("Could not record the heatmap metric")

        return self._result(b64, localised, drawn_by, model)

    @staticmethod
    def _canvas(image: Image.Image, filepath: str, render_path: str | None) -> Image.Image:
        """The picture the overlay is drawn on, which need not be the one it was read from.

        The map is computed at the resolution the localisation figures were measured at
        and drawn at whatever resolution is on disk, so the explanation gets sharper
        without any published number moving. The patch grid is mapped through the
        canvas's own crop box, so the two have to be the same shape: thumbnailing rounds,
        a pixel either way is fine, and anything further falls back rather than draw a
        grid that does not line up.
        """
        if not render_path or render_path == filepath:
            return image
        try:
            canvas = Image.open(render_path).convert("RGB")
        except OSError:
            logger.warning("Could not open %s to draw on; using the map's own picture", render_path)
            return image

        if canvas.size == image.size:
            return canvas
        drift = abs(canvas.width / canvas.height - image.width / image.height)
        if drift > ASPECT_TOLERANCE:
            logger.warning(
                "%s is %s and the map was read from %s; aspect differs by %.3f, not drawing on it",
                render_path,
                canvas.size,
                image.size,
                drift,
            )
            return image
        return canvas

    def _plan(self, query: str, reference: np.ndarray | None):
        if reference is not None and self.image_encoder is not None:
            return self.image_encoder, DINO_PATCH_SIMILARITY, reference_source(reference)
        if query and query.strip():
            return self.encoder, CLIP_CONDITIONAL, "clip"
        return self.encoder, CLIP_UNCONDITIONAL, "clip"

    def _attention(self, image: Image.Image, query: str, method: str, reference):
        """Return the map and the method that actually produced it.

        These are not always the same. A Grad-CAM failure falls back to the
        unconditional rollout, which is a different map measured at a different
        quality: 51.0% against a 50.4% random-patch control on large objects, against
        the conditional map's 80.5%. Reporting it as `clip-query-conditional` hands
        the interface a map measured at chance and the hit rates of one that is not.

        Catching the raising path was only half of it. Two of the encoder's three
        fallbacks return normally, so this saw a successful call and labelled a patch
        similarity map, or a rollout, as the query-conditional one -- and cached it,
        because a map labelled as the one that was asked for is a map that gets cached.
        `explain_query` names what it drew, so all three are now distinguishable here.
        """
        if method == DINO_PATCH_SIMILARITY:
            return self.image_encoder.patch_similarity(image, reference), method
        if method == CLIP_CONDITIONAL:
            try:
                return self.encoder.explain_query(image, query)
            except Exception as exc:
                logger.warning(f"Query-conditional attention failed ({exc}), using image attention")
        return self.encoder.get_image_attention(image), CLIP_UNCONDITIONAL

    @staticmethod
    def _result(b64: str, localised: bool, method: str, model: str) -> HeatmapResult:
        return HeatmapResult(
            image_base64=b64,
            localised=localised,
            reason=None if localised else NOT_LOCALISED,
            method=method,
            model=model,
        )

    def _read_cache(self, paths: dict[bool, str], method: str, model: str) -> HeatmapResult | None:
        for localised, path in paths.items():
            try:
                if os.path.isfile(path):
                    with open(path, "rb") as handle:
                        raw = handle.read()
                    b64 = base64.b64encode(raw).decode("utf-8")
                    return self._result(b64, localised, method, model)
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

        with self._writes_lock:
            self.writes += 1
            due = self.writes % HEATMAP_SWEEP_INTERVAL == 0
        if due:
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
