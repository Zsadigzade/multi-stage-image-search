import logging
import os

import chromadb
import numpy as np
from config import settings

logger = logging.getLogger(__name__)

TEXT_COLLECTION = "images"

NO_DINO_COLLECTION = (
    f"'{settings.DINOV2_COLLECTION_NAME}' is not in the index, so there is no image "
    "space to search. Build it with scripts/index_dinov2.py."
)
DINO_DISABLED = "LOAD_DINOV2 is off, so no image space was loaded."


def open_client():
    return chromadb.PersistentClient(path=settings.DB_PATH)


def open_text_collection(client):
    return client.get_or_create_collection(
        name=TEXT_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def open_named_collection(client, name):
    try:
        if name not in {c.name for c in client.list_collections()}:
            return None
        return client.get_collection(name)
    except Exception as exc:
        logger.warning(f"Could not open collection '{name}': {exc}")
        return None


def open_dino_collection(client, expected_count: int):
    name = settings.DINOV2_COLLECTION_NAME
    collection = open_named_collection(client, name)
    if collection is None:
        return None, NO_DINO_COLLECTION

    count = collection.count()
    if count != expected_count:
        reason = (
            f"'{name}' holds {count} vectors against {expected_count} images. A partial "
            "second space would answer some image queries and not others, so it is not used."
        )
        logger.warning(reason)
        return None, reason

    logger.info(f"Found '{name}' with {count} embeddings.")
    return collection, None


def open_rerank_collection(client):
    name = settings.RERANK_COLLECTION_NAME
    collection = open_named_collection(client, name)
    if collection is None or collection.count() == 0:
        return None
    logger.info(f"Found rerank collection '{name}' with {collection.count()} embeddings.")
    return collection


def query(collection, embedding: np.ndarray, n: int) -> dict:
    return collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=min(n, max(collection.count(), 1)),
        include=["metadatas", "embeddings", "distances"],
    )


def drop_candidate(raw: dict, image_id: str) -> dict:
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


def resolve_local_path(
    collection, image_id: str, directories: tuple[str, ...] | None = None
) -> str | None:
    """Where this image is on disk, searching `directories` in order.

    The order is the caller's choice because the two callers want opposite things. A
    saliency map has to be computed from the resolution every published localisation
    figure was measured at, which is the thumbnail; the overlay should be drawn on the
    best picture available, which is the original.
    """
    try:
        result = collection.get(ids=[image_id], include=["metadatas"])
        if not result["metadatas"]:
            return None
        meta = result["metadatas"][0]
        filename = meta.get("filename", "")

        if filename:
            for directory in directories or (settings.IMAGES_DIR, settings.THUMBNAILS_DIR):
                candidate = os.path.join(directory, filename)
                if os.path.isfile(candidate):
                    return candidate

        stored = meta.get("filepath", "")
        if stored and os.path.isfile(stored):
            return stored
    except Exception:
        logger.debug(f"Could not resolve a local path for {image_id}")
    return None
