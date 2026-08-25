"""
Stage-2 reranker for image search.

Two modes, chosen at startup by what is actually available on disk:

1. `exact-cosine` (default)
   ChromaDB retrieves with approximate HNSW search. This mode re-scores those
   candidates with exact cosine similarity in the same ViT-B/32 space, which can
   reorder near-ties that the ANN index got slightly wrong. It is a correctness
   pass, NOT a stronger model — do not describe it as one.

2. `vit-l14`
   Genuinely stronger reranking: the query is encoded with ViT-L/14 and scored
   against 768-D ViT-L/14 image embeddings stored in a second ChromaDB
   collection. Requires re-indexing the corpus with ViT-L/14 (see the Colab
   notebook). Only in this mode does the rerank model earn its RAM.
"""
import logging

import numpy as np

from .clip_encoder import CLIPEncoder

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Args:
        retrieval_encoder: ViT-B/32 encoder — matches the stored 512-D embeddings.
        rerank_encoder: ViT-L/14 encoder, or None. Used only when `rerank_collection`
            is also present; otherwise it would produce 768-D vectors that cannot be
            compared against the 512-D candidates.
        rerank_collection: ChromaDB collection holding ViT-L/14 image embeddings
            keyed by the same image ids, or None.
    """

    def __init__(
        self,
        retrieval_encoder: CLIPEncoder,
        rerank_encoder: CLIPEncoder | None = None,
        rerank_collection=None,
    ):
        self.retrieval_encoder = retrieval_encoder
        self.rerank_encoder = rerank_encoder
        self.rerank_collection = rerank_collection

        if rerank_encoder is not None and rerank_collection is not None:
            self.mode = "vit-l14"
            logger.info("Reranker ready (ViT-L/14 cross-space scoring)")
        else:
            self.mode = "exact-cosine"
            logger.info(
                "Reranker ready (exact cosine over ViT-B/32 embeddings — "
                "reorders ANN near-ties, does not use a stronger model)"
            )

    # ------------------------------------------------------------------

    def rerank_by_text(
        self,
        query: str,
        candidate_embeddings: np.ndarray,
        candidate_ids: list[str],
        top_k: int = 10,
        query_embedding: np.ndarray | None = None,
    ) -> list[dict]:
        """
        Re-score top-K candidates. Returns {"id", "rerank_score"} sorted descending.

        `query_embedding` lets stage 1 hand over the vector it already computed;
        re-encoding the same query costs about as much as the entire retrieval
        stage. It is only reusable in exact-cosine mode — ViT-L/14 scoring needs
        the query in its own 768-D space.
        """
        if self.mode == "vit-l14":
            scores = self._score_with_rerank_model(query, candidate_ids)
            if scores is not None:
                return self._rank(candidate_ids, scores, top_k)
            logger.warning("ViT-L/14 rerank failed; falling back to exact cosine.")

        if query_embedding is None:
            query_embedding = self.retrieval_encoder.encode_text(query)
        scores = self._cosine_batch(query_embedding, candidate_embeddings)
        return self._rank(candidate_ids, scores, top_k)

    def rerank_by_image(
        self,
        query_image_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        candidate_ids: list[str],
        top_k: int = 10,
    ) -> list[dict]:
        """Rerank by similarity of the query image embedding against candidates."""
        scores = self._cosine_batch(query_image_embedding, candidate_embeddings)
        return self._rank(candidate_ids, scores, top_k)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_with_rerank_model(
        self, query: str, candidate_ids: list[str]
    ) -> np.ndarray | None:
        """Score candidates in ViT-L/14 space, or None if the vectors are unavailable."""
        try:
            stored = self.rerank_collection.get(ids=candidate_ids, include=["embeddings"])
            by_id = dict(zip(stored["ids"], stored["embeddings"], strict=True))
            if len(by_id) != len(candidate_ids):
                logger.warning(
                    "Rerank collection is missing %d of %d candidates.",
                    len(candidate_ids) - len(by_id),
                    len(candidate_ids),
                )
                return None

            embeddings = np.array([by_id[i] for i in candidate_ids], dtype=np.float32)
            query_emb = self.rerank_encoder.encode_text(query)
            return self._cosine_batch(query_emb, embeddings)
        except Exception as exc:
            logger.warning(f"ViT-L/14 rerank scoring failed: {exc}")
            return None

    @staticmethod
    def _rank(ids: list[str], scores: np.ndarray, top_k: int) -> list[dict]:
        ranked = sorted(
            zip(ids, scores.tolist(), strict=True), key=lambda x: x[1], reverse=True
        )
        return [{"id": id_, "rerank_score": float(s)} for id_, s in ranked[:top_k]]

    @staticmethod
    def _cosine_batch(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Pure numpy cosine similarity; both inputs should be L2-normalised."""
        q = query / (np.linalg.norm(query) + 1e-8)
        c = candidates / (np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-8)
        return c @ q   # shape (N,)
