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
    # Stage 2: reranking (larger, ~600MB). Set it to the retrieval model if RAM is tight.
    CLIP_RERANK_MODEL: str = "ViT-L/14"

    # Prompt templating for text queries: "off", "single" or "ensemble".
    # CLIP was trained on captions, not single words, so the published zero-shot
    # results wrap the query in "a photo of a {}". I measured both modes on this
    # index and neither helped, so it stays off. See reports/metrics/prompt-template.md.
    PROMPT_TEMPLATE_MODE: str = "off"

    # Search settings
    RETRIEVAL_TOP_K: int = 50  # Candidates from ChromaDB
    # How many results to return when the request does not say. A request can ask
    # for its own number with top_k, up to app.MAX_TOP_K.
    RERANK_TOP_K: int = 24
    RERANK_BATCH_SIZE: int = 8  # Lower = less RAM, 8 safe for CPU

    # ChromaDB collection with the 768-D ViT-L/14 embeddings. If it exists then
    # stage 2 is real ViT-L/14 reranking. If not, stage 2 is exact cosine in the
    # same ViT-B/32 space as stage 1.
    RERANK_COLLECTION_NAME: str = "images_vitl14"

    # Performance
    # Set to True to skip stage 2 entirely when running on CPU
    SKIP_RERANK_ON_CPU: bool = False
    # Set to False if the laptop cannot hold both CLIP models at once. Ignored
    # unless RERANK_COLLECTION_NAME exists, because there would be nothing for
    # the second model to compare against anyway.
    LOAD_RERANK_MODEL: bool = True

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    # Built React bundle. If this folder has an index.html the backend serves the
    # frontend itself at "/", which is how the Docker image runs: one process, one
    # port, no CORS. In development Vite serves it instead.
    FRONTEND_DIST: str = ""

    # Rate limiting, see backend/ratelimit.py. These numbers are for a public demo
    # on two shared cores, not for throughput.
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_SEARCH_PER_MIN: int = 60
    RATE_LIMIT_SEARCH_BURST: int = 20
    # Heatmaps are the expensive endpoint, so they get their own smaller budget.
    # A results page shows 10 images and someone opening most of their heatmaps is
    # normal, but 30 a minute is already about 10 seconds of CPU per client.
    RATE_LIMIT_HEAVY_PER_MIN: int = 30
    RATE_LIMIT_HEAVY_BURST: int = 10
    # Only turn this on behind a proxy that overwrites X-Forwarded-For. Without a
    # proxy the header comes from the caller, who can then fake a new IP per request.
    TRUST_FORWARDED_FOR: bool = False
    # How many proxies are in front of us. X-Forwarded-For is read this many hops
    # from the right, because anything further left was written by the caller.
    TRUSTED_PROXY_HOPS: int = 1

    # Image serving
    THUMBNAIL_SIZE: tuple[int, int] = (256, 256)
    MAX_IMAGE_UPLOAD_MB: int = 10
    # Biggest side an uploaded image may have. Anything larger is scaled down,
    # keeping the aspect ratio.
    MAX_IMAGE_DIMENSION: int = 1600
    # On-disk heatmap cache. Oldest files are deleted once we pass the limit.
    HEATMAP_CACHE_DIR: str = ""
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

# Make the data folders on import. Failing here is not fatal, because in Docker
# the index is read-only anyway and only the heatmap cache gets written.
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
