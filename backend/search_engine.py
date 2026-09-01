"""The three stages of the search pipeline.

  Stage 1, retrieval: CLIP ViT-B/32 + ChromaDB cosine search, top 50
  Stage 2, re-scoring: exact cosine over those candidates, top 10
  Stage 3, explainability: heatmap for one image, only when asked for

The models load once at startup. Image embeddings are computed ahead of time by
the indexing script, so a normal text search does no image inference.
"""

import base64
import hashlib
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field

import chromadb
import numpy as np
from config import settings
from models.attention_viz import (
    RENDER_VERSION,
    generate_heatmap_base64,
    image_to_base64,
    is_informative,
)
from models.clip_encoder import CLIPEncoder
from models.cross_encoder import CrossEncoderReranker
from PIL import Image

logger = logging.getLogger(__name__)

# How many recent timings each latency bucket keeps. /api/metrics also returns the
# count, because a percentile over three samples means nothing.
METRIC_SAMPLES = 200

# Clean up the heatmap cache once every 50 writes instead of on every request.
# Checking the folder every time meant listing the whole directory just to find
# out there was nothing to delete.
HEATMAP_SWEEP_INTERVAL = 50

# The widest candidate pool a request may ask for.
#
# 200 because the recall ceiling stops moving there. Measured with exact search on
# the 5000-image index: recall@50 89.4%, @100 96.0%, @200 98.7%, @500 99.7%,
# @1000 99.8%. Past 200 a wider pool costs latency and buys almost nothing, so
# offering more would be offering a worse trade with no upside.
# See reports/TECHNICAL_REFERENCE.md section 9.
MAX_POOL = 200

# What the API says when the map did not localise anything. One sentence, because
# it is shown to the user in place of an overlay.
NOT_LOCALISED = (
    "This query does not localise in this image: no region of it pushed the "
    "similarity score up. The picture is shown without an overlay rather than "
    "colouring in noise."
)


@dataclass
class HeatmapResult:
    """A heatmap, and whether it is actually pointing at anything.

    Two fields instead of one string because "here is a map" and "there is no map
    to draw" are different answers, and the second used to be rendered as the
    first -- a confident overlay produced from a signal with nothing positive in
    it. The caller decides what to show; this type makes it impossible to forget
    that there was a decision.
    """

    image_base64: str
    localised: bool
    reason: str | None = None


class UnknownImage(LookupError):
    """Raised when an image id is not in the index."""


@dataclass
class SearchResult:
    image_id: str
    filename: str
    filepath: str
    retrieval_score: float
    rerank_score: float
    thumbnail_url: str


@dataclass
class SearchResponse:
    results: list[SearchResult] = field(default_factory=list)
    total_candidates: int = 0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class SearchEngine:
    def __init__(self):
        t0 = time.time()

        # Retrieval encoder, always loaded.
        self.retrieval_encoder = CLIPEncoder(
            model_name=settings.CLIP_RETRIEVAL_MODEL,
        )

        self.chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
        self.collection = self.chroma_client.get_or_create_collection(
            name="images",
            metadata={"hnsw:space": "cosine"},
        )

        # Optional ViT-L/14 reranker. Only load the 600MB model if the matching
        # collection of 768-D embeddings exists, otherwise there is nothing to
        # compare its vectors against and it would just eat RAM.
        rerank_collection = self._get_rerank_collection()
        rerank_encoder: CLIPEncoder | None = None
        if (
            rerank_collection is not None
            and settings.LOAD_RERANK_MODEL
            and settings.CLIP_RERANK_MODEL != settings.CLIP_RETRIEVAL_MODEL
        ):
            try:
                rerank_encoder = CLIPEncoder(model_name=settings.CLIP_RERANK_MODEL)
            except Exception as exc:
                logger.warning(
                    f"Could not load rerank model ({exc}). "
                    "Stage 2 falls back to exact cosine in the retrieval space."
                )
                rerank_collection = None

        self.reranker = CrossEncoderReranker(
            self.retrieval_encoder, rerank_encoder, rerank_collection
        )

        # Stage 2 can be turned off completely on a slow CPU.
        self.skip_rerank = settings.SKIP_RERANK_ON_CPU and self.retrieval_encoder.device == "cpu"
        if self.skip_rerank:
            logger.info("SKIP_RERANK_ON_CPU is set, so stage 2 is off and we keep stage 1 order.")

        self.metrics = self._new_metrics()
        self._heatmap_writes = 0

        logger.info(
            f"SearchEngine ready in {time.time() - t0:.1f}s. "
            f"Index has {self.collection.count()} images."
        )

    def active_rerank_model_name(self) -> str | None:
        """Name of the rerank model that is loaded, or None if stage 2 is plain cosine.

        We read the reranker's own mode instead of settings.CLIP_RERANK_MODEL,
        because the setting says "ViT-L/14" even when nothing was loaded.
        """
        if self.reranker.mode != "vit-l14":
            return None
        return self.reranker.rerank_encoder.model_name

    def rerank_mode(self) -> str:
        """What stage 2 is doing right now: "vit-l14" or "exact-cosine"."""
        return self.reranker.mode

    @staticmethod
    def _new_metrics() -> dict:
        """Recent latencies, one bucket per stage instead of one per request.

        Stage 2 costs about 0.2 ms against stage 1's 40 ms, which is the main
        measurement of this pipeline and is invisible in a single total. "modes"
        counts which kind of search the samples came from.
        """
        return {
            "retrieval_ms": deque(maxlen=METRIC_SAMPLES),
            "rerank_ms": deque(maxlen=METRIC_SAMPLES),
            "total_ms": deque(maxlen=METRIC_SAMPLES),
            "heatmap_ms": deque(maxlen=METRIC_SAMPLES),
            "modes": {"text": 0, "image": 0, "similar": 0},
        }

    def _record_search(
        self, mode: str, retrieval_ms: float, rerank_ms: float, total_ms: float
    ) -> None:
        """Never let a metrics problem break a search."""
        try:
            self.metrics["retrieval_ms"].append(retrieval_ms)
            self.metrics["rerank_ms"].append(rerank_ms)
            self.metrics["total_ms"].append(total_ms)
            if mode in self.metrics["modes"]:
                self.metrics["modes"][mode] += 1
        except Exception:
            logger.debug("Could not record search metrics")

    def add_image(self, image_path: str) -> str:
        """Add one image file to ChromaDB and make its thumbnail.

        Returns the new image id, which is the filename without the extension.
        """
        try:
            from pathlib import Path

            from PIL import Image

            p = Path(image_path)
            if not p.is_file():
                raise FileNotFoundError(image_path)

            img = Image.open(p).convert("RGB")
            emb = self.retrieval_encoder.encode_image(img)

            img_id = p.stem
            metadata = {"filename": p.name, "filepath": str(p.resolve())}

            # Add to collection
            self.collection.add(ids=[img_id], embeddings=[emb.tolist()], metadatas=[metadata])

            # Generate thumbnail
            try:
                thumb_path = os.path.join(settings.THUMBNAILS_DIR, p.name)
                if not os.path.isfile(thumb_path):
                    img.thumbnail(settings.THUMBNAIL_SIZE)
                    img.convert("RGB").save(thumb_path, "JPEG", quality=85)
            except Exception:
                logger.warning(f"Could not create thumbnail for {p.name}")

            return img_id
        except Exception as exc:
            logger.error(f"Failed to add image {image_path}: {exc}")
            raise

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def search_text(
        self, query: str, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        """Text search through both stages.

        top_k is how many results the caller wants. Stage 2 can only reorder the
        candidates stage 1 found, so top_k is clamped to the pool.

        pool is how many candidates stage 1 fetches, defaulting to
        RETRIEVAL_TOP_K. It is exposed because the pool is the ceiling on
        everything downstream: measured with exact search, recall@50 is 89.4% and
        recall@100 is 96.0%, so widening it buys 6.6 points of reachable ceiling
        for a few milliseconds. The default is unchanged, because every number in
        reports/ was measured at 50.
        """
        if not query.strip():
            return SearchResponse()

        top_k = self._effective_top_k(top_k, pool)

        t_start = time.time()

        # Stage 1: retrieval
        t1 = time.time()
        query_emb = self.retrieval_encoder.encode_text(query)
        raw = self._chroma_query(query_emb, n=self._effective_pool(pool))
        retrieval_ms = (time.time() - t1) * 1000

        if not raw["ids"][0]:
            return SearchResponse()

        # Stage 2: re-scoring
        t2 = time.time()
        results = self._rerank_text(query, raw, query_emb, top_k=top_k)
        rerank_ms = (time.time() - t2) * 1000

        return self._finish("text", results, len(raw["ids"][0]), retrieval_ms, rerank_ms, t_start)

    async def search_image(
        self, image: Image.Image, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        """Image search through both stages. top_k and pool work as in search_text."""
        top_k = self._effective_top_k(top_k, pool)

        t_start = time.time()

        t1 = time.time()
        query_emb = self.retrieval_encoder.encode_image(image)
        raw = self._chroma_query(query_emb, n=self._effective_pool(pool))
        retrieval_ms = (time.time() - t1) * 1000

        if not raw["ids"][0]:
            return SearchResponse()

        t2 = time.time()
        results = self._rerank_image(query_emb, raw, top_k=top_k)
        rerank_ms = (time.time() - t2) * 1000

        return self._finish("image", results, len(raw["ids"][0]), retrieval_ms, rerank_ms, t_start)

    async def search_similar(
        self, image_id: str, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        """Find images similar to one already in the index, using its id.

        The embedding is already stored, so nothing has to be encoded. This is the
        only search mode that runs no CLIP inference.

        Raises UnknownImage if the id is not in the collection.
        """
        top_k = self._effective_top_k(top_k, pool)

        t_start = time.time()

        t1 = time.time()
        stored = self.collection.get(ids=[image_id], include=["embeddings"])
        embeddings = stored.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            raise UnknownImage(image_id)

        query_emb = np.asarray(embeddings[0], dtype=np.float32)
        # Ask for one extra candidate, because the query image is its own nearest
        # neighbour and gets dropped below. Otherwise asking for 50 gives back 49.
        raw = self._chroma_query(query_emb, n=self._effective_pool(pool) + 1)
        raw = self._drop_candidate(raw, image_id)
        retrieval_ms = (time.time() - t1) * 1000

        if not raw["ids"][0]:
            return SearchResponse()

        t2 = time.time()
        results = self._rerank_image(query_emb, raw, top_k=top_k)
        rerank_ms = (time.time() - t2) * 1000

        return self._finish(
            "similar", results, len(raw["ids"][0]), retrieval_ms, rerank_ms, t_start
        )

    @staticmethod
    def _drop_candidate(raw: dict, image_id: str) -> dict:
        """Remove one id from a ChromaDB result and keep the lists lined up.

        ids, metadatas, distances and embeddings all use the same positions. If we
        removed an item from one list only, every following result would end up
        with its neighbour's filename and score. So filter all four by index.
        """
        ids = list(raw["ids"][0])
        keep = [i for i, candidate in enumerate(ids) if candidate != image_id]

        def _take(key):
            values = raw.get(key)
            if values is None or values[0] is None:
                return [None]
            row = list(values[0])
            return [[row[i] for i in keep]]

        return {
            "ids": [[ids[i] for i in keep]],
            "metadatas": _take("metadatas"),
            "distances": _take("distances"),
            "embeddings": _take("embeddings"),
        }

    def _finish(
        self,
        mode: str,
        results: list[SearchResult],
        total_candidates: int,
        retrieval_ms: float,
        rerank_ms: float,
        t_start: float,
    ) -> SearchResponse:
        """Take the timings, save them, and build the response.

        total_ms is measured once and used for both, so the number in the response
        and the number in /api/metrics are the same reading.
        """
        total_ms = (time.time() - t_start) * 1000
        self._record_search(mode, retrieval_ms, rerank_ms, total_ms)
        return SearchResponse(
            results=results,
            total_candidates=total_candidates,
            retrieval_ms=round(retrieval_ms, 1),
            rerank_ms=round(rerank_ms, 1),
            total_ms=round(total_ms, 1),
        )

    @staticmethod
    def _heatmap_cache_key(image_id: str, query: str, mtime: float) -> str:
        """Name a cached overlay by everything that decides what it looks like.

        The inputs -- image, query, model, the file's mtime -- and the renderer's
        own version. That last part matters because none of the others move when
        the drawing code changes: when the geometry fix landed on 2026-09-01 every
        entry cached before it would have gone on being served with the bug in it,
        and nothing in the cache said which entries were which.
        """
        key = (
            f"{image_id}|{query or ''}|{settings.CLIP_RETRIEVAL_MODEL}"
            f"|{int(mtime)}|v{RENDER_VERSION}"
        )
        return hashlib.sha256(key.encode()).hexdigest()

    def get_heatmap(self, image_id: str, query: str) -> HeatmapResult:
        """Make the heatmap for one image and one text query.

        The attention depends on the query, so the same image gives a different
        map for a different query.

        Returns the picture together with whether it localised anything. A query
        that matches no part of the image produces a map with nothing positive in
        it, and that used to be min-max normalised into a confident, inverted
        overlay. Saying so is the honest answer, and the caller renders the plain
        image instead.
        """
        filepath = self._resolve_local_path(image_id)
        if not filepath:
            raise FileNotFoundError(f"Image not found locally: {image_id}")

        image = Image.open(filepath).convert("RGB")
        # Cache key: the inputs -- image id, query, model, the file's mtime -- plus
        # the renderer's own version. Without that last part a change to how the
        # overlay is drawn leaves every existing entry being served as though
        # nothing happened, which is what the geometry fix would have done.
        try:
            mtime = os.path.getmtime(filepath)
        except Exception:
            mtime = 0

        key_hash = self._heatmap_cache_key(image_id, query, mtime)
        cache_path = os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}.jpg")
        # A second name for the same key, used when the map did not localise. The
        # flag has to survive the cache: reading back only the JPEG would turn a
        # suppressed map into an ordinary one on the next request.
        flat_path = os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}-flat.jpg")

        # Use the cached file if we already made this one.
        for path, localised in ((cache_path, True), (flat_path, False)):
            try:
                if os.path.isfile(path):
                    with open(path, "rb") as f:
                        raw = f.read()
                    return HeatmapResult(
                        image_base64=base64.b64encode(raw).decode("utf-8"),
                        localised=localised,
                        reason=None if localised else NOT_LOCALISED,
                    )
            except Exception:
                logger.debug("Heatmap cache read failed; regenerating")

        t0 = time.time()

        # With a query use Grad-CAM, without one fall back to plain attention.
        if query and query.strip():
            try:
                attention = self.retrieval_encoder.get_query_conditional_attention(image, query)
            except Exception as exc:
                logger.warning(f"Query-conditional attention failed ({exc}), using image attention")
                attention = self.retrieval_encoder.get_image_attention(image)
        else:
            attention = self.retrieval_encoder.get_image_attention(image)

        # A map with nothing positive in it, or with its weight spread evenly over
        # every patch, is not pointing at anything. Draw the plain image and say so
        # rather than colouring in noise.
        localised = is_informative(attention)

        try:
            if localised:
                b64 = generate_heatmap_base64(
                    image,
                    attention,
                    model_name=settings.CLIP_RETRIEVAL_MODEL,
                )
            else:
                b64 = image_to_base64(image)
        except Exception as exc:
            logger.error(f"Heatmap generation failed: {exc}")
            raise

        cache_path = cache_path if localised else flat_path

        wrote = False
        try:
            raw = base64.b64decode(b64)
            with open(cache_path, "wb") as f:
                f.write(raw)
            wrote = True
        except Exception:
            logger.debug("Failed to write heatmap cache; continuing without caching")

        if wrote:
            self._heatmap_writes += 1
            if self._heatmap_writes % HEATMAP_SWEEP_INTERVAL == 0:
                self._sweep_heatmap_cache()

        try:
            self.metrics["heatmap_ms"].append((time.time() - t0) * 1000)
        except Exception:
            logger.debug("Could not record heatmap metric")

        return HeatmapResult(
            image_base64=b64,
            localised=localised,
            reason=None if localised else NOT_LOCALISED,
        )

    def _sweep_heatmap_cache(self) -> None:
        """Delete the oldest cached heatmaps until we are back under the limit.

        Runs once every HEATMAP_SWEEP_INTERVAL writes. Running it on every request
        meant listing the whole folder just to find out nothing had to go.
        """
        try:
            max_files = settings.HEATMAP_CACHE_MAX_FILES
            files = [
                os.path.join(settings.HEATMAP_CACHE_DIR, fn)
                for fn in os.listdir(settings.HEATMAP_CACHE_DIR)
                if fn.endswith(".jpg")
            ]
            if len(files) <= max_files:
                return
            files_sorted = sorted(files, key=os.path.getmtime)
            for old in files_sorted[: len(files_sorted) - max_files]:
                try:
                    os.remove(old)
                except OSError:
                    pass
        except Exception:
            logger.debug("Heatmap cache eviction failed")

    def get_image_path(self, image_id: str) -> str | None:
        return self._get_filepath(image_id)

    def get_index_size(self) -> int:
        return self.collection.count()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_rerank_collection(self):
        """Return the ViT-L/14 collection if it was built, otherwise None.

        It is made by re-indexing everything with ViT-L/14 in the Colab notebook.
        It does not exist by default, which is why stage 2 is normally exact cosine.
        """
        try:
            existing = {c.name for c in self.chroma_client.list_collections()}
            if settings.RERANK_COLLECTION_NAME not in existing:
                return None
            collection = self.chroma_client.get_collection(settings.RERANK_COLLECTION_NAME)
            if collection.count() == 0:
                return None
            logger.info(
                f"Found rerank collection '{settings.RERANK_COLLECTION_NAME}' "
                f"with {collection.count()} embeddings."
            )
            return collection
        except Exception as exc:
            logger.warning(f"Could not open rerank collection: {exc}")
            return None

    @staticmethod
    def _effective_pool(pool: int | None) -> int:
        """How many candidates stage 1 should fetch for this request.

        A request may widen its own pool. The default stays RETRIEVAL_TOP_K, which
        is what every reported number was measured at -- widening is a thing the
        user can ask for, never something that happens quietly underneath a
        benchmark.
        """
        if pool is None:
            return settings.RETRIEVAL_TOP_K
        return max(1, min(int(pool), MAX_POOL))

    @classmethod
    def _effective_top_k(cls, top_k: int | None, pool: int | None = None) -> int:
        """Work out how many results to return, given what stage 1 fetched.

        In one place because text, image and similar search all need the same
        answer. If they drifted apart the result picker would work on one tab and
        not on another.
        """
        if top_k is None:
            top_k = settings.RERANK_TOP_K
        return max(1, min(int(top_k), cls._effective_pool(pool)))

    @staticmethod
    def _default_top_k(top_k: int | None) -> int:
        """Fill in the server default, and do not clamp.

        The helpers below are only ever reached through search_text, search_image
        or search_similar, each of which has already resolved top_k against *this
        request's* pool. Clamping again here against settings.RETRIEVAL_TOP_K
        threw that away: a request with pool=200 and top_k=80 passed validation,
        retrieved 200 candidates, and then came back with 50 results and no error
        -- the same silent truncation this whole parameter has now produced twice.

        The real bound at this point is how many candidates are actually in hand,
        and the slices below already enforce that.
        """
        return max(1, int(settings.RERANK_TOP_K if top_k is None else top_k))

    def _retrieval_order(self, raw: dict, top_k: int | None = None) -> list[SearchResult]:
        """Stage 1 order, used when stage 2 is turned off."""
        top_k = self._default_top_k(top_k)
        ids = raw["ids"][0]
        metas = raw["metadatas"][0]
        scores = [1.0 - d for d in raw["distances"][0]]
        return [
            self._build_result(i, m, s, s)
            for i, m, s in list(zip(ids, metas, scores, strict=True))[:top_k]
        ]

    def _chroma_query(self, embedding: np.ndarray, n: int) -> dict:
        return self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=min(n, max(self.collection.count(), 1)),
            include=["metadatas", "embeddings", "distances"],
        )

    def _rerank_text(
        self,
        query: str,
        raw: dict,
        query_emb: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        top_k = self._default_top_k(top_k)
        if self.skip_rerank:
            return self._retrieval_order(raw, top_k=top_k)

        reranked = self.reranker.rerank_by_text(
            query=query,
            candidate_embeddings=np.array(raw["embeddings"][0], dtype=np.float32),
            candidate_ids=raw["ids"][0],
            top_k=top_k,
            query_embedding=query_emb,
        )
        return self._assemble(raw, reranked)

    def _rerank_image(
        self, query_emb: np.ndarray, raw: dict, top_k: int | None = None
    ) -> list[SearchResult]:
        top_k = self._default_top_k(top_k)
        if self.skip_rerank:
            return self._retrieval_order(raw, top_k=top_k)

        reranked = self.reranker.rerank_by_image(
            query_image_embedding=query_emb,
            candidate_embeddings=np.array(raw["embeddings"][0], dtype=np.float32),
            candidate_ids=raw["ids"][0],
            top_k=top_k,
        )
        return self._assemble(raw, reranked)

    def _assemble(self, raw: dict, reranked: list[dict]) -> list[SearchResult]:
        """Match each re-scored id back to its metadata and its stage 1 score.

        The raw lists are still in stage 1 order while reranked is in stage 2
        order, so everything has to be looked up by id. Using dictionaries here
        instead of ids.index() inside the loop, which was O(n^2) and easy to get
        wrong by one position.
        """
        ids = raw["ids"][0]
        meta_by_id = dict(zip(ids, raw["metadatas"][0], strict=True))
        # ChromaDB gives cosine distance, we want similarity.
        retrieval_by_id = {i: 1.0 - d for i, d in zip(ids, raw["distances"][0], strict=True)}

        return [
            self._build_result(
                r["id"],
                meta_by_id[r["id"]],
                retrieval_by_id[r["id"]],
                r["rerank_score"],
            )
            for r in reranked
        ]

    def _build_result(
        self, image_id: str, meta: dict, retrieval_score: float, rerank_score: float
    ) -> SearchResult:
        filename = meta.get("filename", image_id)
        filepath = meta.get("filepath", "")
        return SearchResult(
            image_id=image_id,
            filename=filename,
            filepath=filepath,
            retrieval_score=round(float(retrieval_score), 4),
            rerank_score=round(float(rerank_score), 4),
            thumbnail_url=f"/api/images/{image_id}/thumbnail",
        )

    def _resolve_local_path(self, image_id: str) -> str | None:
        """Find the file for an image on this machine.

        Tries in order:
        1. data/images/{filename}, the full size image if we have it
        2. data/thumbnails/{filename}, which is what we normally have
        3. the filepath saved in ChromaDB, which is a Colab path and usually wrong

        Returns the first one that exists, or None.
        """
        try:
            result = self.collection.get(ids=[image_id], include=["metadatas"])
            if not result["metadatas"]:
                return None
            meta = result["metadatas"][0]
            filename = meta.get("filename", "")

            if filename:
                local = os.path.join(settings.IMAGES_DIR, filename)
                if os.path.isfile(local):
                    return local

                thumb = os.path.join(settings.THUMBNAILS_DIR, filename)
                if os.path.isfile(thumb):
                    return thumb

            # Only works if the indexing ran on this same machine.
            stored = meta.get("filepath", "")
            if stored and os.path.isfile(stored):
                return stored

        except Exception:
            pass
        return None

    def _get_filepath(self, image_id: str) -> str | None:
        return self._resolve_local_path(image_id)
