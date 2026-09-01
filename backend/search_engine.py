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

METRIC_SAMPLES = 200

HEATMAP_SWEEP_INTERVAL = 50

MAX_POOL = 200

NOT_LOCALISED = (
    "This query does not localise in this image: no region of it pushed the "
    "similarity score up. The picture is shown without an overlay rather than "
    "colouring in noise."
)


@dataclass
class HeatmapResult:
    image_base64: str
    localised: bool
    reason: str | None = None


class UnknownImage(LookupError):
    pass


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

        self.retrieval_encoder = CLIPEncoder(
            model_name=settings.CLIP_RETRIEVAL_MODEL,
        )

        self.chroma_client = chromadb.PersistentClient(path=settings.DB_PATH)
        self.collection = self.chroma_client.get_or_create_collection(
            name="images",
            metadata={"hnsw:space": "cosine"},
        )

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

        self.dino_encoder = None
        self.dino_collection = self._get_dino_collection()
        if self.dino_collection is not None and settings.LOAD_DINOV2:
            try:
                from models.dino_encoder import DinoEncoder

                self.dino_encoder = DinoEncoder(model_name=settings.DINOV2_MODEL)
            except Exception as exc:
                logger.warning(
                    f"Could not load {settings.DINOV2_MODEL} ({exc}). "
                    "Image queries fall back to CLIP."
                )
                self.dino_collection = None
        else:
            self.dino_collection = None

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
        if self.reranker.mode != "vit-l14":
            return None
        return self.reranker.rerank_encoder.model_name

    def rerank_mode(self) -> str:
        return self.reranker.mode

    @staticmethod
    def _new_metrics() -> dict:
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
        try:
            self.metrics["retrieval_ms"].append(retrieval_ms)
            self.metrics["rerank_ms"].append(rerank_ms)
            self.metrics["total_ms"].append(total_ms)
            if mode in self.metrics["modes"]:
                self.metrics["modes"][mode] += 1
        except Exception:
            logger.debug("Could not record search metrics")

    def add_image(self, image_path: str) -> str:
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

            self.collection.add(ids=[img_id], embeddings=[emb.tolist()], metadatas=[metadata])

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

    async def search_text(
        self, query: str, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        if not query.strip():
            return SearchResponse()

        top_k = self._effective_top_k(top_k, pool)

        t_start = time.time()

        t1 = time.time()
        query_emb = self.retrieval_encoder.encode_text(query)
        raw = self._chroma_query(query_emb, n=self._effective_pool(pool))
        retrieval_ms = (time.time() - t1) * 1000

        if not raw["ids"][0]:
            return SearchResponse()

        t2 = time.time()
        results = self._rerank_text(query, raw, query_emb, top_k=top_k)
        rerank_ms = (time.time() - t2) * 1000

        return self._finish("text", results, len(raw["ids"][0]), retrieval_ms, rerank_ms, t_start)

    async def search_image(
        self, image: Image.Image, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        top_k = self._effective_top_k(top_k, pool)

        t_start = time.time()

        t1 = time.time()
        query_emb = self._encode_image_query(image)
        raw = self._image_query(query_emb, n=self._effective_pool(pool))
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
        top_k = self._effective_top_k(top_k, pool)

        t_start = time.time()

        t1 = time.time()
        stored = self._image_collection().get(ids=[image_id], include=["embeddings"])
        embeddings = stored.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            raise UnknownImage(image_id)

        query_emb = np.asarray(embeddings[0], dtype=np.float32)
        raw = self._image_query(query_emb, n=self._effective_pool(pool) + 1)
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
        key = (
            f"{image_id}|{query or ''}|{settings.CLIP_RETRIEVAL_MODEL}"
            f"|{int(mtime)}|v{RENDER_VERSION}"
        )
        return hashlib.sha256(key.encode()).hexdigest()

    def get_heatmap(self, image_id: str, query: str) -> HeatmapResult:
        filepath = self._resolve_local_path(image_id)
        if not filepath:
            raise FileNotFoundError(f"Image not found locally: {image_id}")

        image = Image.open(filepath).convert("RGB")
        try:
            mtime = os.path.getmtime(filepath)
        except Exception:
            mtime = 0

        key_hash = self._heatmap_cache_key(image_id, query, mtime)
        cache_path = os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}.jpg")
        flat_path = os.path.join(settings.HEATMAP_CACHE_DIR, f"{key_hash}-flat.jpg")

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

        if query and query.strip():
            try:
                attention = self.retrieval_encoder.get_query_conditional_attention(image, query)
            except Exception as exc:
                logger.warning(f"Query-conditional attention failed ({exc}), using image attention")
                attention = self.retrieval_encoder.get_image_attention(image)
        else:
            attention = self.retrieval_encoder.get_image_attention(image)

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

    def image_space(self) -> str:
        return "dinov2" if self.dino_encoder is not None else "clip"

    def active_image_model_name(self) -> str | None:
        if self.dino_encoder is None:
            return None
        return self.dino_encoder.model_name

    def _get_dino_collection(self):
        try:
            existing = {c.name for c in self.chroma_client.list_collections()}
            if settings.DINOV2_COLLECTION_NAME not in existing:
                return None
            collection = self.chroma_client.get_collection(settings.DINOV2_COLLECTION_NAME)
            if collection.count() != self.collection.count():
                logger.warning(
                    f"'{settings.DINOV2_COLLECTION_NAME}' holds {collection.count()} vectors "
                    f"against {self.collection.count()} images. A partial second space would "
                    "answer some image queries and not others, so it is not used."
                )
                return None
            logger.info(
                f"Found '{settings.DINOV2_COLLECTION_NAME}' with {collection.count()} embeddings."
            )
            return collection
        except Exception as exc:
            logger.warning(f"Could not open the DINOv2 collection: {exc}")
            return None

    def _get_rerank_collection(self):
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
        if pool is None:
            return settings.RETRIEVAL_TOP_K
        return max(1, min(int(pool), MAX_POOL))

    @classmethod
    def _effective_top_k(cls, top_k: int | None, pool: int | None = None) -> int:
        if top_k is None:
            top_k = settings.RERANK_TOP_K
        return max(1, min(int(top_k), cls._effective_pool(pool)))

    @staticmethod
    def _default_top_k(top_k: int | None) -> int:
        return max(1, int(settings.RERANK_TOP_K if top_k is None else top_k))

    def _retrieval_order(self, raw: dict, top_k: int | None = None) -> list[SearchResult]:
        top_k = self._default_top_k(top_k)
        ids = raw["ids"][0]
        metas = raw["metadatas"][0]
        scores = [1.0 - d for d in raw["distances"][0]]
        return [
            self._build_result(i, m, s, s)
            for i, m, s in list(zip(ids, metas, scores, strict=True))[:top_k]
        ]

    def _chroma_query(self, embedding: np.ndarray, n: int) -> dict:
        return self._query_collection(self.collection, embedding, n)

    def _image_collection(self):
        return self.dino_collection if self.dino_encoder is not None else self.collection

    def _query_collection(self, collection, embedding: np.ndarray, n: int) -> dict:
        return collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=min(n, max(collection.count(), 1)),
            include=["metadatas", "embeddings", "distances"],
        )

    def _image_query(self, embedding: np.ndarray, n: int) -> dict:
        return self._query_collection(self._image_collection(), embedding, n)

    def _encode_image_query(self, image: Image.Image) -> np.ndarray:
        if self.dino_encoder is not None:
            return self.dino_encoder.encode_image(image)
        return self.retrieval_encoder.encode_image(image)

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
        ids = raw["ids"][0]
        meta_by_id = dict(zip(ids, raw["metadatas"][0], strict=True))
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

            stored = meta.get("filepath", "")
            if stored and os.path.isfile(stored):
                return stored

        except Exception:
            pass
        return None

    def _get_filepath(self, image_id: str) -> str | None:
        return self._resolve_local_path(image_id)
