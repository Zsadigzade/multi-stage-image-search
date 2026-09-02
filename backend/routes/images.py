import logging
from typing import Annotated

import engine_state
from fastapi import APIRouter, HTTPException, Query

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/images")


@router.get("/{image_id}/heatmap")
async def get_heatmap(
    image_id: str,
    query: Annotated[str, Query(description="Text query used to generate the heatmap")],
):
    engine = engine_state.require_engine()
    try:
        heatmap = engine.get_heatmap(image_id, query)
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
    }
