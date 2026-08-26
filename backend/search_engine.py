"""
SearchEngine: orchestrates the three-stage retrieval pipeline.

  Stage 1 — Retrieval: CLIP ViT-B/32 + ChromaDB cosine search → top-50
  Stage 2 — Reranking: CLIP ViT-L/14 rescoring          → top-10
  Stage 3 — Explainability: Attention-Rollout heatmap    → on demand

Design principles (laptop-friendly):
- Models loaded once at startup and reused.
- Embeddings are pre-computed (via indexing notebook / script) so NO CLIP
  inference happens during a typical search if the DB is warm.
- Reranking uses stored ViT-B/32 embeddings + the stronger ViT-L/14 TEXT
  encoder (query-side only), which is lightweight.
- Heatmaps are generated on-demand per image click, not for all results.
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
from models.attention_viz import generate_heatmap_base64
from models.clip_encoder import CLIPEncoder
from models.cross_encoder import CrossEncoderReranker
from PIL import Image

logger = logging.getLogger(__name__)

# How many recent samples each latency bucket keeps. Percentiles over fewer than
# a handful of these mean very little, which is why the API reports the count
# alongside them.
METRIC_SAMPLES = 200

# Heatmap cache eviction used to list the whole cache directory on every single
# request, just to find out whether it needed to do anything. It now sweeps once
# per this many writes. The counter is per-process and resets on restart, so the
# cache can briefly sit above HEATMAP_CACHE_MAX_FILES — acceptable for a JPEG
# cache, which this is, rather than a quota, which it is not.
HEATMAP_SWEEP_INTERVAL = 50


class UnknownImage(LookupError):
    """Raised when a caller names an image id the index does not hold."""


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

        # --- CLIP retrieval encoder (always loaded) ---
        self.retrieval_encoder = CLIPEncoder(
            model_name=settings.CLIP_RETRIEVAL_MODEL,
        )

        # --- ChromaDB ---
        self.chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
        self.collection = self.chroma_client.get_or_create_collection(
            name="images",
            metadata={"hnsw:space": "cosine"},
        )

        # --- Optional ViT-L/14 rerank space ---
        # Only worth loading the 600MB rerank model if a matching collection of
        # 768-D image embeddings exists; otherwise its vectors have nothing to be
        # compared against and it would sit in RAM unused.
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

        # Stage 2 can be skipped entirely on slow CPUs.
        self.skip_rerank = settings.SKIP_RERANK_ON_CPU and self.retrieval_encoder.device == "cpu"
        if self.skip_rerank:
            logger.info("SKIP_RERANK_ON_CPU is set — stage 2 disabled, using retrieval order.")

        logger.info(
            f"SearchEngine ready in {time.time() - t0:.1f}s. "
            f"Index has {self.collection.count()} images."
        )

    def active_rerank_model_name(self) -> str | None:
        """
        The rerank model that is actually loaded, or None when stage 2 is exact
        cosine in the retrieval space.

        Reported instead of `settings.CLIP_RERANK_MODEL` because that setting is
        a plan, not a fact: it holds "ViT-L/14" whenever the config says so, even
        with LOAD_RERANK_MODEL off and no `images_vitl14` collection to score
        against. `CrossEncoderReranker.mode` is decided from what was actually
        constructed, so it is the honest source.
        """
        if self.reranker.mode != "vit-l14":
            return None
        return self.reranker.rerank_encoder.model_name

    def rerank_mode(self) -> str:
        """`"vit-l14"` or `"exact-cosine"` — what stage 2 is doing right now."""
        return self.reranker.mode
        self.metrics = self._new_metrics()
        self._heatmap_writes = 0

    @staticmethod
    def _new_metrics() -> dict:
        """
        Recent latencies, per stage rather than per request.

        A single mean over whole-request times hid the two things worth knowing:
        which stage the time went to, and what the slow end of the distribution
        looks like. Stage 2 costing 0.2 ms against stage 1's 40 ms is the
        headline measurement of this pipeline, and it is invisible in a total.

        `modes` counts how the samples were produced, so a percentile can be read
        with the knowledge that, say, most of it came from text search.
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
        """Best effort: a metrics failure must never fail a search."""
        try:
            self.metrics["retrieval_ms"].append(retrieval_ms)
            self.metrics["rerank_ms"].append(rerank_ms)
            self.metrics["total_ms"].append(total_ms)
            if mode in self.metrics["modes"]:
                self.metrics["modes"][mode] += 1
        except Exception:
            logger.debug("Could not record search metrics")

    def add_image(self, image_path: str) -> str:
        """Index a single image file into ChromaDB and generate thumbnail.

        Returns the new image id (stem of filename).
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

    async def search_text(self, query: str, top_k: int | None = None) -> SearchResponse:
        """
        Full three-stage text search.

        `top_k` is how many results the caller wants back. It cannot exceed the
        candidate pool stage 1 retrieves — stage 2 can only order what it was
        given — so it is clamped to RETRIEVAL_TOP_K rather than silently
        promising more than the pipeline can produce.
        """
        if not query.strip():
            return SearchResponse()

        top_k = self._effective_top_k(top_k)

        t_start = time.time()

        # Stage 1 — Retrieval
        t1 = time.time()
        query_emb = self.retrieval_encoder.encode_text(query)
        raw = self._chroma_query(query_emb, n=settings.RETRIEVAL_TOP_K)
        retrieval_ms = (time.time() - t1) * 1000

        if not raw["ids"][0]:
            return SearchResponse()

        # Stage 2 — Reranking
        t2 = time.time()
        results = self._rerank_text(query, raw, query_emb, top_k=top_k)
        rerank_ms = (time.time() - t2) * 1000

        return self._finish("text", results, len(raw["ids"][0]), retrieval_ms, rerank_ms, t_start)

    async def search_image(self, image: Image.Image, top_k: int | None = None) -> SearchResponse:
        """Full three-stage image-similarity search. See search_text re: top_k."""
        top_k = self._effective_top_k(top_k)

        t_start = time.time()

        t1 = time.time()
        query_emb = self.retrieval_encoder.encode_image(image)
        raw = self._chroma_query(query_emb, n=settings.RETRIEVAL_TOP_K)
        retrieval_ms = (time.time() - t1) * 1000

        if not raw["ids"][0]:
            return SearchResponse()

        t2 = time.time()
        results = self._rerank_image(query_emb, raw, top_k=top_k)
        rerank_ms = (time.time() - t2) * 1000

        return self._finish("image", results, len(raw["ids"][0]), retrieval_ms, rerank_ms, t_start)

    async def search_similar(self, image_id: str, top_k: int | None = None) -> SearchResponse:
        """
        Find images like one already in the index, by its id.

        The frontend used to answer this by downloading the full image into the
        browser, wrapping it in a File, and posting it back to /api/search/image
        — a round trip carrying an image the server had indexed itself. The
        embedding is already stored, so there is nothing to encode: this is the
        only search mode that runs no CLIP inference at all.

        Raises UnknownImage if the id is not in the collection.
        """
        top_k = self._effective_top_k(top_k)

        t_start = time.time()

        t1 = time.time()
        stored = self.collection.get(ids=[image_id], include=["embeddings"])
        embeddings = stored.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            raise UnknownImage(image_id)

        query_emb = np.asarray(embeddings[0], dtype=np.float32)
        # One candidate more than usual, because the query image is its own
        # nearest neighbour and is about to be dropped. Without the extra slot a
        # request for the maximum 50 results could only ever return 49.
        raw = self._chroma_query(query_emb, n=settings.RETRIEVAL_TOP_K + 1)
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
        """
        Remove one id from a ChromaDB result, keeping the parallel lists aligned.

        Every list here is indexed by the same position, so dropping from one
        and not the others would silently pair each remaining id with its
        neighbour's score and metadata. That is why this filters by index rather
        than by value, once, for all four lists.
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
        """
        Stamp the timings, record them, and build the response.

        The reported `total_ms` and the recorded one are now the same reading.
        They used to be two separate `time.time()` calls a few microseconds
        apart, which meant the metric and the response could never quite be
        reconciled.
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

    def get_heatmap(self, image_id: str, query: str) -> str:
        """
        Generate base64-encoded heatmap for a specific image + text query.
        Called on-demand when the user clicks "Show Heatmap".

        Uses query-conditional attention: highlights image regions relevant to the query.
        """
        filepath = self._resolve_local_path(image_id)
        if not filepath:
            raise FileNotFoundError(f"Image not found locally: {image_id}")

        image = Image.open(filepath).convert("RGB")
        # Build cache key using image path mtime, query, and model name
        try:
            mtime = os.path.getmtime(filepath)
        except Exception:
            mtime = 0

        key_str = f"{image_id}|{query or ''}|{settings.CLIP_RETRIEVAL_MODEL}|{int(mtime)}"
        key_hash = hashlib.sha256(key_str.encode()).hexdigest()
        cache_path = os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}.jpg")

        # Return cached heatmap if available
        try:
            if os.path.isfile(cache_path):
                with open(cache_path, "rb") as f:
                    raw = f.read()
                return base64.b64encode(raw).decode("utf-8")
        except Exception:
            logger.debug("Heatmap cache read failed; regenerating")

        t0 = time.time()

        # Use query-conditional attention if query provided, fallback to image attention
        if query and query.strip():
            try:
                attention = self.retrieval_encoder.get_query_conditional_attention(image, query)
            except Exception as exc:
                logger.warning(f"Query-conditional attention failed ({exc}), using image attention")
                attention = self.retrieval_encoder.get_image_attention(image)
        else:
            attention = self.retrieval_encoder.get_image_attention(image)

        # Generate heatmap base64 string, cache on disk (raw JPEG bytes), then return base64
        try:
            b64 = generate_heatmap_base64(
                image,
                attention,
                model_name=settings.CLIP_RETRIEVAL_MODEL,
            )
        except Exception as exc:
            logger.error(f"Heatmap generation failed: {exc}")
            raise

        wrote = False
        try:
            raw = base64.b64decode(b64)
            with open(cache_path, "wb") as f:
                f.write(raw)
            wrote = True
        except Exception:
            logger.debug("Failed to write heatmap cache; continuing without caching")

        if wrote:
            self._heatmap_writes = getattr(self, "_heatmap_writes", 0) + 1
            if self._heatmap_writes % HEATMAP_SWEEP_INTERVAL == 0:
                self._sweep_heatmap_cache()

        try:
            self.metrics["heatmap_ms"].append((time.time() - t0) * 1000)
        except Exception:
            logger.debug("Could not record heatmap metric")

        return b64

    def _sweep_heatmap_cache(self) -> None:
        """
        Drop the oldest cached heatmaps back down to the configured ceiling.

        Called once per HEATMAP_SWEEP_INTERVAL writes rather than on every
        request. The old code ran this listdir-and-stat sweep on every heatmap
        call, including the overwhelming majority that were nowhere near the
        limit — an O(cache size) scan to answer "no".
        """
        try:
            max_files = getattr(settings, "HEATMAP_CACHE_MAX_FILES", 500)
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
        """
        Return the ViT-L/14 embedding collection if it has been built, else None.

        Populated by re-indexing the corpus with ViT-L/14 (see the Colab notebook).
        Absent by default, which is why stage 2 normally runs as exact cosine.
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
    def _effective_top_k(top_k: int | None) -> int:
        """
        Resolve the requested result count against what stage 1 will retrieve.

        Kept in one place because three call sites need the same answer and a
        drift between them would show up as "the picker works for text search
        but not for image search".
        """
        if top_k is None:
            top_k = settings.RERANK_TOP_K
        return max(1, min(int(top_k), settings.RETRIEVAL_TOP_K))

    def _retrieval_order(self, raw: dict, top_k: int | None = None) -> list[SearchResult]:
        """Stage-1 order, used when stage 2 is disabled."""
        top_k = self._effective_top_k(top_k)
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
        top_k = self._effective_top_k(top_k)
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
        top_k = self._effective_top_k(top_k)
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
        """
        Pair each reranked id with its metadata and its stage-1 score.

        The candidate lists are still in stage-1 order while `reranked` is in
        stage-2 order, so every lookup here has to go through the id. The
        previous version did that with `metas[ids.index(r["id"])]` inside a
        comprehension — a linear scan per result, so O(n²) over the candidate
        pool, and one subscript away from silently attaching the wrong filename
        to a score.
        """
        ids = raw["ids"][0]
        meta_by_id = dict(zip(ids, raw["metadatas"][0], strict=True))
        # ChromaDB cosine distance → similarity.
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
        """
        Resolve the local filesystem path for an image.

        Priority order:
        1. data/images/{filename}   — images downloaded to laptop
        2. data/thumbnails/{filename} — thumbnails downloaded to laptop
        3. Stored filepath in ChromaDB metadata (may be a Colab path, will fail on Windows)

        Returns the first path that actually exists on disk, or None.
        """
        try:
            result = self.collection.get(ids=[image_id], include=["metadatas"])
            if not result["metadatas"]:
                return None
            meta = result["metadatas"][0]
            filename = meta.get("filename", "")

            # Check local images dir
            if filename:
                local = os.path.join(settings.IMAGES_DIR, filename)
                if os.path.isfile(local):
                    return local

                # Fallback to local thumbnail if full image is not available.
                thumb = os.path.join(settings.THUMBNAILS_DIR, filename)
                if os.path.isfile(thumb):
                    return thumb

            # Check stored filepath (works if running on same machine as indexing)
            stored = meta.get("filepath", "")
            if stored and os.path.isfile(stored):
                return stored

        except Exception:
            pass
        return None

    def _get_filepath(self, image_id: str) -> str | None:
        return self._resolve_local_path(image_id)
