"""Stage 2 of the pipeline. It picks one of two modes at startup.

1. "exact-cosine", the default.
   ChromaDB searches with HNSW, which is approximate. This mode scores the same
   candidates again with exact cosine in the same ViT-B/32 space, so it can fix
   near-ties that the index put in the wrong order. It is a correctness check and
   not a better model, so it should not be called a reranker.

2. "vit-l14".
   Real reranking. The query is encoded with ViT-L/14 and compared against 768-D
   ViT-L/14 image embeddings in a second collection. That collection has to be
   built first by re-indexing everything with ViT-L/14 in the Colab notebook.
"""

import logging

import numpy as np

from .clip_encoder import CLIPEncoder

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Scores the candidates that stage 1 found.

    retrieval_encoder is the ViT-B/32 encoder, the same one that made the stored
    512-D vectors. rerank_encoder is the ViT-L/14 encoder or None, and it is only
    used when rerank_collection is there too, because 768-D vectors cannot be
    compared with 512-D ones. rerank_collection holds the ViT-L/14 embeddings
    under the same image ids.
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
                "Reranker ready (exact cosine over ViT-B/32 embeddings, "
                "reorders near-ties only, no stronger model)"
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
        """Score the candidates again and return them sorted, best first.

        query_embedding is the vector stage 1 already made. Passing it in avoids
        encoding the same query twice, which would cost about as much as the whole
        retrieval stage. It cannot be reused in vit-l14 mode, because there the
        query has to be encoded into the 768-D space instead.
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
        """Score candidates against a query image embedding."""
        scores = self._cosine_batch(query_image_embedding, candidate_embeddings)
        return self._rank(candidate_ids, scores, top_k)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score_with_rerank_model(self, query: str, candidate_ids: list[str]) -> np.ndarray | None:
        """Score in ViT-L/14 space, or return None if the vectors are missing."""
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
        ranked = sorted(zip(ids, scores.tolist(), strict=True), key=lambda x: x[1], reverse=True)
        return [{"id": id_, "rerank_score": float(s)} for id_, s in ranked[:top_k]]

    @staticmethod
    def _cosine_batch(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Cosine similarity in numpy. Both inputs get normalised first."""
        q = query / (np.linalg.norm(query) + 1e-8)
        c = candidates / (np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-8)
        return c @ q  # shape (N,)
