import logging
import os
import time

import image_index
import numpy as np
from config import settings
from heatmap_service import HeatmapService
from metrics import SearchMetrics
from models.clip_encoder import CLIPEncoder
from models.cross_encoder import CrossEncoderReranker
from PIL import Image
from query_refs import QueryRefs
from search_types import (
    HeatmapResult,
    ImageSpaceUnavailable,
    SearchResponse,
    SearchResult,
    UnknownImage,
)
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

MAX_POOL = 200


class SearchEngine:
    def __init__(self):
        t0 = time.time()

        self.retrieval_encoder = CLIPEncoder(model_name=settings.CLIP_RETRIEVAL_MODEL)

        self.chroma_client = image_index.open_client()
        self.collection = image_index.open_text_collection(self.chroma_client)

        self.reranker = self._build_reranker()

        self.dino_encoder = None
        self.dino_collection = None
        self.image_space_reason: str | None = None
        self._load_image_space()

        self.skip_rerank = settings.SKIP_RERANK_ON_CPU and self.retrieval_encoder.device == "cpu"
        if self.skip_rerank:
            logger.info("SKIP_RERANK_ON_CPU is set, so stage 2 is off and we keep stage 1 order.")

        self.metrics = SearchMetrics()
        self.query_refs = QueryRefs()
        self.heatmaps = HeatmapService(
            self.retrieval_encoder, self.metrics, image_encoder=self.dino_encoder
        )

        logger.info(
            f"SearchEngine ready in {time.time() - t0:.1f}s. "
            f"Index has {self.collection.count()} images."
        )

    def _build_reranker(self) -> CrossEncoderReranker:
        rerank_collection = image_index.open_rerank_collection(self.chroma_client)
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

        return CrossEncoderReranker(self.retrieval_encoder, rerank_encoder, rerank_collection)

    def _load_image_space(self) -> None:
        if not settings.LOAD_DINOV2:
            self.image_space_reason = image_index.DINO_DISABLED
            return

        collection, reason = image_index.open_dino_collection(
            self.chroma_client, self.collection.count()
        )
        if collection is None:
            self.image_space_reason = reason
            return

        try:
            from models.dino_encoder import DinoEncoder

            self.dino_encoder = DinoEncoder(model_name=settings.DINOV2_MODEL)
        except Exception as exc:
            self.image_space_reason = f"{settings.DINOV2_MODEL} did not load: {exc}"
            logger.warning(self.image_space_reason)
            return

        self.dino_collection = collection

    def image_space(self) -> str | None:
        return "dinov2" if self.dino_encoder is not None else None

    def active_image_model_name(self) -> str | None:
        return None if self.dino_encoder is None else self.dino_encoder.model_name

    def active_rerank_model_name(self) -> str | None:
        if self.reranker.mode != "vit-l14":
            return None
        return self.reranker.rerank_encoder.model_name

    def rerank_mode(self) -> str:
        return self.reranker.mode

    def get_index_size(self) -> int:
        return self.collection.count()

    def get_image_path(self, image_id: str) -> str | None:
        """The picture a saliency map is computed from: the thumbnail, deliberately.

        Every localisation figure this project publishes was measured on the 256 px
        thumbnails. A map computed from the original is a different map with no
        measurement behind it, so this prefers the thumbnail even when the original is
        on disk, and `get_render_path` is what reaches for the original.
        """
        return image_index.resolve_local_path(
            self.collection, image_id, (settings.THUMBNAILS_DIR, settings.IMAGES_DIR)
        )

    def get_render_path(self, image_id: str) -> str | None:
        """The picture the overlay is drawn on: the original when it is on disk."""
        return image_index.resolve_local_path(
            self.collection, image_id, (settings.IMAGES_DIR, settings.THUMBNAILS_DIR)
        )

    def add_image(self, image_path: str) -> str:
        from pathlib import Path

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(image_path)

        image = Image.open(path).convert("RGB")
        embedding = self.retrieval_encoder.encode_image(image)
        image_id = path.stem

        self.collection.add(
            ids=[image_id],
            embeddings=[embedding.tolist()],
            metadatas=[{"filename": path.name, "filepath": str(path.resolve())}],
        )
        self._write_thumbnail(image, path.name)
        return image_id

    @staticmethod
    def _write_thumbnail(image: Image.Image, filename: str) -> None:
        try:
            thumb_path = os.path.join(settings.THUMBNAILS_DIR, filename)
            if not os.path.isfile(thumb_path):
                image.thumbnail(settings.THUMBNAIL_SIZE)
                image.convert("RGB").save(thumb_path, "JPEG", quality=85)
        except Exception:
            logger.warning(f"Could not create a thumbnail for {filename}")

    async def search_text(
        self, query: str, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        if not query.strip():
            return SearchResponse()

        resolved_k = self._effective_top_k(top_k, pool)
        state: dict = {}

        def retrieve():
            state["query_emb"] = self.retrieval_encoder.encode_text(query)
            return image_index.query(
                self.collection, state["query_emb"], self._effective_pool(pool)
            )

        def rank(raw):
            return self._rank_by_text(query, raw, state["query_emb"], resolved_k)

        return await run_in_threadpool(self._execute, "text", retrieve, rank)

    async def search_image(
        self, image: Image.Image, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        collection = self._image_collection()
        resolved_k = self._effective_top_k(top_k, pool)
        state: dict = {}

        def retrieve():
            state["query_emb"] = self.dino_encoder.encode_image(image)
            return image_index.query(collection, state["query_emb"], self._effective_pool(pool))

        def rank(raw):
            return self._rank_by_image(state["query_emb"], raw, resolved_k)

        return await run_in_threadpool(self._execute, "image", retrieve, rank, state)

    async def search_similar(
        self, image_id: str, top_k: int | None = None, pool: int | None = None
    ) -> SearchResponse:
        collection = self._image_collection()
        resolved_k = self._effective_top_k(top_k, pool)
        state: dict = {}

        def retrieve():
            stored = collection.get(ids=[image_id], include=["embeddings"])
            embeddings = stored.get("embeddings")
            if embeddings is None or len(embeddings) == 0:
                raise UnknownImage(image_id)
            state["query_emb"] = np.asarray(embeddings[0], dtype=np.float32)
            raw = image_index.query(collection, state["query_emb"], self._effective_pool(pool) + 1)
            return image_index.drop_candidate(raw, image_id)

        def rank(raw):
            return self._rank_by_image(state["query_emb"], raw, resolved_k)

        return await run_in_threadpool(self._execute, "similar", retrieve, rank, state)

    def _execute(self, mode: str, retrieve, rank, state: dict | None = None) -> SearchResponse:
        t_start = time.time()

        t1 = time.time()
        raw = retrieve()
        retrieval_ms = (time.time() - t1) * 1000

        if not raw["ids"][0]:
            return SearchResponse()

        t2 = time.time()
        results = rank(raw)
        rerank_ms = (time.time() - t2) * 1000

        total_ms = (time.time() - t_start) * 1000
        try:
            self.metrics.record_search(mode, retrieval_ms, rerank_ms, total_ms)
        except Exception:
            logger.debug("Could not record search metrics")

        return SearchResponse(
            results=results,
            total_candidates=len(raw["ids"][0]),
            retrieval_ms=round(retrieval_ms, 1),
            rerank_ms=round(rerank_ms, 1),
            total_ms=round(total_ms, 1),
            query_ref=self._remember_query(state),
        )

    def _remember_query(self, state: dict | None) -> str | None:
        if state is None or "query_emb" not in state:
            return None
        return self.query_refs.put(state["query_emb"])

    def get_heatmap(self, image_id: str, query: str, query_ref: str | None = None) -> HeatmapResult:
        filepath = self.get_image_path(image_id)
        if not filepath:
            raise FileNotFoundError(f"Image not found locally: {image_id}")
        return self.heatmaps.render(
            image_id,
            filepath,
            query,
            reference=self.query_refs.get(query_ref),
            render_path=self.get_render_path(image_id),
        )

    def assert_image_space(self) -> None:
        self._image_collection()

    def _image_collection(self):
        if self.dino_encoder is None or self.dino_collection is None:
            raise ImageSpaceUnavailable(self.image_space_reason or image_index.NO_DINO_COLLECTION)
        return self.dino_collection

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

    def _rank_by_text(
        self, query: str, raw: dict, query_emb: np.ndarray, top_k: int
    ) -> list[SearchResult]:
        if self.skip_rerank:
            return self._retrieval_order(raw, top_k)
        return self._assemble(
            raw,
            self.reranker.rerank_by_text(
                query=query,
                candidate_embeddings=np.array(raw["embeddings"][0], dtype=np.float32),
                candidate_ids=raw["ids"][0],
                top_k=top_k,
                query_embedding=query_emb,
            ),
        )

    def _rank_by_image(self, query_emb: np.ndarray, raw: dict, top_k: int) -> list[SearchResult]:
        if self.skip_rerank:
            return self._retrieval_order(raw, top_k)
        return self._assemble(
            raw,
            self.reranker.rerank_by_image(
                query_image_embedding=query_emb,
                candidate_embeddings=np.array(raw["embeddings"][0], dtype=np.float32),
                candidate_ids=raw["ids"][0],
                top_k=top_k,
            ),
        )

    def _retrieval_order(self, raw: dict, top_k: int) -> list[SearchResult]:
        rows = zip(raw["ids"][0], raw["metadatas"][0], raw["distances"][0], strict=True)
        return [
            self._build_result(image_id, meta, 1.0 - distance, 1.0 - distance)
            for image_id, meta, distance in list(rows)[:top_k]
        ]

    def _assemble(self, raw: dict, reranked: list[dict]) -> list[SearchResult]:
        ids = raw["ids"][0]
        meta_by_id = dict(zip(ids, raw["metadatas"][0], strict=True))
        retrieval_by_id = {i: 1.0 - d for i, d in zip(ids, raw["distances"][0], strict=True)}

        return [
            self._build_result(
                row["id"],
                meta_by_id[row["id"]],
                retrieval_by_id[row["id"]],
                row["rerank_score"],
            )
            for row in reranked
        ]

    @staticmethod
    def _build_result(
        image_id: str, meta: dict, retrieval_score: float, rerank_score: float
    ) -> SearchResult:
        return SearchResult(
            image_id=image_id,
            filename=meta.get("filename", image_id),
            filepath=meta.get("filepath", ""),
            retrieval_score=round(float(retrieval_score), 4),
            rerank_score=round(float(rerank_score), 4),
            thumbnail_url=f"/api/images/{image_id}/thumbnail",
        )
