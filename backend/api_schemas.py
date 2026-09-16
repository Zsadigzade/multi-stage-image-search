import os

from config import settings
from fastapi import HTTPException
from pydantic import BaseModel, Field
from retrieval_engine import MAX_POOL, RetrievalEngine
from retrieval_types import RetrievalResponse, RetrievalResult

MAX_TOP_K = settings.RETRIEVAL_TOP_K

TopK = Field(
    default=None,
    ge=1,
    le=MAX_POOL,
    description=(
        f"How many results to return. The real ceiling is this request's candidate "
        f"pool, {MAX_TOP_K} by default and up to {MAX_POOL} if pool is raised. Omit "
        "for the server default."
    ),
)

Pool = Field(
    default=None,
    ge=1,
    le=MAX_POOL,
    description=(
        f"How many candidates stage 1 retrieves (1-{MAX_POOL}). Omit for the server "
        "default. Widening raises the ceiling on what any ranking can reach."
    ),
)


def check_top_k(top_k: int | None, pool: int | None = None) -> None:
    ceiling = RetrievalEngine._effective_pool(pool)
    if top_k is not None and top_k > ceiling:
        raise HTTPException(
            422,
            f"top_k={top_k} exceeds the {ceiling} candidates stage 1 retrieves. "
            f"Ask for {ceiling} or fewer, or raise pool.",
        )


class TextQuery(BaseModel):
    query: str
    top_k: int | None = TopK
    pool: int | None = Pool


class ImageURLQuery(BaseModel):
    url: str
    top_k: int | None = TopK
    pool: int | None = Pool


class RetrievalResultOut(BaseModel):
    image_id: str
    filename: str
    retrieval_score: float
    rerank_score: float
    thumbnail_url: str
    full_url: str


class RetrievalResponseOut(BaseModel):
    results: list[RetrievalResultOut]
    total_candidates: int
    retrieval_ms: float
    rerank_ms: float
    total_ms: float
    query: str
    query_ref: str | None = None


def result_to_out(result: RetrievalResult) -> RetrievalResultOut:
    has_thumb = os.path.isfile(os.path.join(settings.THUMBNAILS_DIR, result.filename))
    has_full = os.path.isfile(os.path.join(settings.IMAGES_DIR, result.filename))

    thumb_url = f"/media/thumbnails/{result.filename}"
    full_url = f"/media/images/{result.filename}"

    return RetrievalResultOut(
        image_id=result.image_id,
        filename=result.filename,
        retrieval_score=result.retrieval_score,
        rerank_score=result.rerank_score,
        thumbnail_url=thumb_url if has_thumb else full_url,
        full_url=full_url if has_full else thumb_url,
    )


def response_to_out(response: RetrievalResponse, query: str) -> RetrievalResponseOut:
    return RetrievalResponseOut(
        results=[result_to_out(r) for r in response.results],
        total_candidates=response.total_candidates,
        retrieval_ms=response.retrieval_ms,
        rerank_ms=response.rerank_ms,
        total_ms=response.total_ms,
        query=query,
        query_ref=response.query_ref,
    )
