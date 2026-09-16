from typing import Annotated

import engine_state
import image_intake
from api_schemas import (
    ImageURLQuery,
    RetrievalResponseOut,
    TextQuery,
    check_top_k,
    response_to_out,
)
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from retrieval_engine import MAX_POOL
from retrieval_types import ImageSpaceUnavailable, UnknownImage
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/api")

TopKQuery = Annotated[int | None, Query(ge=1, le=MAX_POOL)]
PoolQuery = Annotated[int | None, Query(ge=1, le=MAX_POOL)]


def _image_space_error(exc: ImageSpaceUnavailable) -> HTTPException:
    return HTTPException(503, f"Image queries are unavailable. {exc.reason}")


def _require_image_space(engine) -> None:
    try:
        engine.assert_image_space()
    except ImageSpaceUnavailable as exc:
        raise _image_space_error(exc) from exc


@router.post("/retrieve/text", response_model=RetrievalResponseOut)
async def retrieve_text(body: TextQuery):
    check_top_k(body.top_k, body.pool)
    engine = engine_state.require_engine()
    response = await engine.retrieve_text(body.query, top_k=body.top_k, pool=body.pool)
    return response_to_out(response, body.query)


@router.post("/retrieve/image", response_model=RetrievalResponseOut)
async def retrieve_image(
    request: Request,
    file: Annotated[UploadFile, File()],
    top_k: TopKQuery = None,
    pool: PoolQuery = None,
):
    check_top_k(top_k, pool)
    engine = engine_state.require_engine()
    _require_image_space(engine)

    # Refuse before consuming. The size limit lived inside load_image_from_bytes, so
    # `await file.read()` had already materialised the whole body -- any size at all --
    # before anything checked it. Same family as the URL fetcher that resolved and
    # fetched before reaching the check that made the request impossible.
    image_intake.assert_declared_size(request.headers.get("content-length"))
    raw = await file.read(image_intake.max_upload_bytes() + 1)
    image = await run_in_threadpool(image_intake.load_image_from_bytes, raw)
    response = await engine.retrieve_image(image, top_k=top_k, pool=pool)

    return response_to_out(response, "image-query")


@router.post("/retrieve/image_url", response_model=RetrievalResponseOut)
async def retrieve_image_url(body: ImageURLQuery):
    check_top_k(body.top_k, body.pool)
    engine = engine_state.require_engine()
    _require_image_space(engine)

    # Off the event loop. The fetch is a blocking socket read of an attacker-chosen
    # host, and both launchers run a single uvicorn worker, so doing it here froze
    # every other request -- /api/health went from 4 ms to 7.8 s behind one slow URL.
    # assert_fetchable_url's getaddrinfo blocks too and moves with it.
    raw = await run_in_threadpool(image_intake.fetch_image_bytes, body.url)
    image = await run_in_threadpool(image_intake.load_image_from_bytes, raw)
    response = await engine.retrieve_image(image, top_k=body.top_k, pool=body.pool)

    return response_to_out(response, body.url)


@router.get("/similar/{image_id}", response_model=RetrievalResponseOut)
async def retrieve_similar(
    image_id: str,
    top_k: TopKQuery = None,
    pool: PoolQuery = None,
):
    check_top_k(top_k, pool)
    engine = engine_state.require_engine()
    try:
        response = await engine.retrieve_similar(image_id, top_k=top_k, pool=pool)
    except UnknownImage:
        raise HTTPException(404, f"Image {image_id} is not in the index.") from None
    except ImageSpaceUnavailable as exc:
        raise _image_space_error(exc) from exc

    return response_to_out(response, f"similar:{image_id}")
