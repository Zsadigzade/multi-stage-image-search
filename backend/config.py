import os

from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Paths
    DATA_DIR: str = os.path.join(os.path.dirname(__file__), "..", "data")
    IMAGES_DIR: str = ""
    EMBEDDINGS_DIR: str = ""
    DB_PATH: str = ""
    THUMBNAILS_DIR: str = ""

    # CLIP models
    # Stage 1: fast retrieval (small, ~340MB)
    CLIP_RETRIEVAL_MODEL: str = "ViT-B/32"
    # Stage 2: reranking (larger, ~600MB) — set same as retrieval if RAM is tight
    CLIP_RERANK_MODEL: str = "ViT-L/14"

    # Prompt templating for text queries: "off", "single", or "ensemble".
    # CLIP was trained on captions rather than bare nouns, so wrapping a query
    # in "a photo of a {}" and averaging several wordings is what the published
    # zero-shot numbers do. Default off until measured on this index — see
    # reports/metrics/prompt-template.md. Applied in CLIPEncoder.encode_text,
    # so it reaches text search and stage-2 rerank scoring; Grad-CAM tokenizes
    # the raw query separately and is unaffected.
    PROMPT_TEMPLATE_MODE: str = "off"

    # Search settings
    RETRIEVAL_TOP_K: int = 50  # Candidates from ChromaDB
    # Default results returned when a request does not ask for a specific count.
    # Callers override it per request with top_k (see app.MAX_TOP_K for the cap).
    RERANK_TOP_K: int = 24  # Final results after reranking
    RERANK_BATCH_SIZE: int = 8  # Lower = less RAM, 8 safe for CPU

    # ChromaDB collection holding 768-D ViT-L/14 image embeddings. When this
    # collection exists, stage 2 becomes genuine ViT-L/14 reranking; when it does
    # not, stage 2 is exact cosine re-scoring in the ViT-B/32 retrieval space.
    RERANK_COLLECTION_NAME: str = "images_vitl14"

    # Performance
    # Set to True to skip stage 2 entirely when running on CPU
    SKIP_RERANK_ON_CPU: bool = False
    # Set to False if your laptop can't load both CLIP models at once.
    # Ignored unless RERANK_COLLECTION_NAME exists — no point loading a model
    # whose embedding space has nothing to compare against.
    LOAD_RERANK_MODEL: bool = True

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    # Built React bundle. When this directory contains an index.html the backend
    # serves the SPA itself at "/", which is how the container runs: one process,
    # one port, same origin, and CORS stops mattering. In development Vite serves
    # the SPA instead and this stays empty.
    FRONTEND_DIST: str = ""

    # Rate limiting (see backend/ratelimit.py). Sized for a public demo on two
    # shared cores, not for throughput.
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_SEARCH_PER_MIN: int = 60
    RATE_LIMIT_SEARCH_BURST: int = 20
    # 30/min sustained with a burst of 10: a results page shows 10 images, and a
    # visitor who opens most of their heatmaps is behaving normally, not abusing
    # anything. 30 heatmaps is about 10 s of CPU per minute per client, which is
    # still a bound worth having.
    RATE_LIMIT_HEAVY_PER_MIN: int = 30
    RATE_LIMIT_HEAVY_BURST: int = 10
    # Only enable behind a reverse proxy that overwrites X-Forwarded-For. With
    # no proxy in front, the header is caller-controlled and defeats the limiter.
    TRUST_FORWARDED_FOR: bool = False
    # How many proxies sit in front of this process. X-Forwarded-For is read from
    # the right by this many hops, because everything to the left of the innermost
    # trusted proxy is caller-supplied and therefore forgeable.
    TRUSTED_PROXY_HOPS: int = 1

    # Image serving
    THUMBNAIL_SIZE: tuple[int, int] = (256, 256)
    MAX_IMAGE_UPLOAD_MB: int = 10
    # Incoming image handling
    # Maximum dimension (width or height) for uploaded images. Larger images
    # will be downscaled to this value while keeping aspect ratio.
    MAX_IMAGE_DIMENSION: int = 1600
    # Heatmap cache (on-disk)
    HEATMAP_CACHE_DIR: str = ""
    # Maximum number of cached heatmap files to keep (LRU eviction)
    HEATMAP_CACHE_MAX_FILES: int = 500

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @field_validator("PROMPT_TEMPLATE_MODE")
    @classmethod
    def check_template_mode(cls, v):
        allowed = ("off", "single", "ensemble")
        if v not in allowed:
            raise ValueError(f"PROMPT_TEMPLATE_MODE must be one of {allowed}, got {v!r}")
        return v

    @field_validator("IMAGES_DIR", mode="before")
    @classmethod
    def set_images_dir(cls, v, info):
        if v:
            return v
        data_dir = info.data.get("DATA_DIR", "data")
        return os.path.join(data_dir, "images")

    @field_validator("EMBEDDINGS_DIR", mode="before")
    @classmethod
    def set_embeddings_dir(cls, v, info):
        if v:
            return v
        data_dir = info.data.get("DATA_DIR", "data")
        return os.path.join(data_dir, "embeddings")

    @field_validator("DB_PATH", mode="before")
    @classmethod
    def set_db_path(cls, v, info):
        if v:
            return v
        data_dir = info.data.get("DATA_DIR", "data")
        return os.path.join(data_dir, "chroma_db")

    @field_validator("THUMBNAILS_DIR", mode="before")
    @classmethod
    def set_thumbnails_dir(cls, v, info):
        if v:
            return v
        data_dir = info.data.get("DATA_DIR", "data")
        return os.path.join(data_dir, "thumbnails")

    @field_validator("HEATMAP_CACHE_DIR", mode="before")
    @classmethod
    def set_heatmap_cache_dir(cls, v, info):
        if v:
            return v
        data_dir = info.data.get("DATA_DIR", "data")
        return os.path.join(data_dir, "heatmap_cache")

    @field_validator("FRONTEND_DIST", mode="before")
    @classmethod
    def set_frontend_dist(cls, v, info):
        if v:
            return v
        return os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")


settings = Settings()

# Ensure directories exist at import time. A read-only mount is not fatal: the
# container bakes the index in read-only and only the heatmap cache is written,
# so a failure here should surface when a write is actually attempted rather
# than crash the process at import.
for d in [
    settings.IMAGES_DIR,
    settings.EMBEDDINGS_DIR,
    settings.DB_PATH,
    settings.THUMBNAILS_DIR,
    settings.HEATMAP_CACHE_DIR,
]:
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
