import logging
from typing import Annotated

import engine_state
from fastapi import APIRouter, HTTPException, Query
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/images")


@router.get("/{image_id}/heatmap")
async def get_heatmap(
    image_id: str,
    query: Annotated[str, Query(description="Text query used to generate the heatmap")],
    query_ref: Annotated[
        str | None,
        Query(
            description=(
                "Handle for the query image of an image search, returned by that "
                "search. Present means the map is drawn in the space that ranked "
                "the result; absent falls back to CLIP."
            )
        ),
    ] = None,
):
    engine = engine_state.require_engine()
    try:
        heatmap = await run_in_threadpool(engine.get_heatmap, image_id, query, query_ref)
    except FileNotFoundError:
        raise HTTPException(404, f"Image {image_id} not found on disk.") from None
    except Exception as exc:
        logger.error(f"Heatmap error: {exc}")
        raise HTTPException(500, "Could not generate heatmap.") from exc

    return {
        "heatmap_base64": heatmap.image_base64,
        "image_id": image_id,
        "localised": heatmap.localised,
        "reason": heatmap.reason,
        "method": heatmap.method,
        "model": heatmap.model,
    }
