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
import logging
import os
from dataclasses import dataclass, field
from typing import Optional
import hashlib
import base64

import chromadb
import numpy as np
from PIL import Image

from config import settings
from models.clip_encoder import CLIPEncoder
from models.cross_encoder import CrossEncoderReranker
from models.attention_viz import generate_heatmap_base64, generate_heatmap

logger = logging.getLogger(__name__)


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
        import time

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
        rerank_encoder: Optional[CLIPEncoder] = None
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
        self.skip_rerank = (
            settings.SKIP_RERANK_ON_CPU and self.retrieval_encoder.device == "cpu"
        )
        if self.skip_rerank:
            logger.info("SKIP_RERANK_ON_CPU is set — stage 2 disabled, using retrieval order.")

        logger.info(
            f"SearchEngine ready in {time.time()-t0:.1f}s. "
            f"Index has {self.collection.count()} images."
        )
        # Simple in-memory metrics (recent timings)
        self.metrics = {
            "search_times_ms": [],
            "heatmap_times_ms": [],
        }

    def add_image(self, image_path: str) -> str:
        """Index a single image file into ChromaDB and generate thumbnail.

        Returns the new image id (stem of filename).
        """
        try:
            from pathlib import Path
            from PIL import Image
            import numpy as np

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
        import time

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

        total_ms = (time.time() - t_start) * 1000
        # Record metric
        try:
            self.metrics["search_times_ms"].append(total_ms)
            if len(self.metrics["search_times_ms"]) > 200:
                self.metrics["search_times_ms"].pop(0)
        except Exception:
            pass

        return SearchResponse(
            results=results,
            total_candidates=len(raw["ids"][0]),
            retrieval_ms=round(retrieval_ms, 1),
            rerank_ms=round(rerank_ms, 1),
            total_ms=round((time.time() - t_start) * 1000, 1),
        )

    async def search_image(
        self, image: Image.Image, top_k: int | None = None
    ) -> SearchResponse:
        """Full three-stage image-similarity search. See search_text re: top_k."""
        import time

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

        total_ms = (time.time() - t_start) * 1000
        try:
            self.metrics["search_times_ms"].append(total_ms)
            if len(self.metrics["search_times_ms"]) > 200:
                self.metrics["search_times_ms"].pop(0)
        except Exception:
            pass

        return SearchResponse(
            results=results,
            total_candidates=len(raw["ids"][0]),
            retrieval_ms=round(retrieval_ms, 1),
            rerank_ms=round(rerank_ms, 1),
            total_ms=round((time.time() - t_start) * 1000, 1),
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
        
        import time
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

        try:
            raw = base64.b64decode(b64)
            with open(cache_path, "wb") as f:
                f.write(raw)
        except Exception:
            logger.debug("Failed to write heatmap cache; continuing without caching")

        # Evict old cache entries if exceeding limit
        try:
            max_files = getattr(settings, "HEATMAP_CACHE_MAX_FILES", 500)
            files = [os.path.join(settings.HEATMAP_CACHE_DIR, fn) for fn in os.listdir(settings.HEATMAP_CACHE_DIR) if fn.endswith('.jpg')]
            if len(files) > max_files:
                files_sorted = sorted(files, key=lambda p: os.path.getmtime(p))
                for old in files_sorted[: len(files_sorted) - max_files]:
                    try:
                        os.remove(old)
                    except Exception:
                        pass
        except Exception:
            logger.debug("Heatmap cache eviction failed")

        # Record heatmap generation time
        try:
            self.metrics["heatmap_times_ms"].append((time.time() - t0) * 1000)
            if len(self.metrics["heatmap_times_ms"]) > 200:
                self.metrics["heatmap_times_ms"].pop(0)
        except Exception:
            pass

        return b64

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
            for i, m, s in list(zip(ids, metas, scores))[:top_k]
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

        ids = raw["ids"][0]
        metas = raw["metadatas"][0]
        embeddings = np.array(raw["embeddings"][0], dtype=np.float32)
        # ChromaDB cosine distance → similarity
        distances = raw["distances"][0]
        retrieval_scores = [1.0 - d for d in distances]

        reranked = self.reranker.rerank_by_text(
            query=query,
            candidate_embeddings=embeddings,
            candidate_ids=ids,
            top_k=top_k,
            query_embedding=query_emb,
        )

        # Map rerank scores back to full result objects
        score_map = {r["id"]: r["rerank_score"] for r in reranked}
        ret_score_map = dict(zip(ids, retrieval_scores))

        return [
            self._build_result(r["id"], metas[ids.index(r["id"])],
                               ret_score_map[r["id"]], r["rerank_score"])
            for r in reranked
        ]

    def _rerank_image(
        self, query_emb: np.ndarray, raw: dict, top_k: int | None = None
    ) -> list[SearchResult]:
        top_k = self._effective_top_k(top_k)
        if self.skip_rerank:
            return self._retrieval_order(raw, top_k=top_k)

        ids = raw["ids"][0]
        metas = raw["metadatas"][0]
        embeddings = np.array(raw["embeddings"][0], dtype=np.float32)
        distances = raw["distances"][0]
        retrieval_scores = [1.0 - d for d in distances]

        reranked = self.reranker.rerank_by_image(
            query_image_embedding=query_emb,
            candidate_embeddings=embeddings,
            candidate_ids=ids,
            top_k=top_k,
        )

        score_map = {r["id"]: r["rerank_score"] for r in reranked}
        ret_score_map = dict(zip(ids, retrieval_scores))

        return [
            self._build_result(r["id"], metas[ids.index(r["id"])],
                               ret_score_map[r["id"]], r["rerank_score"])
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
