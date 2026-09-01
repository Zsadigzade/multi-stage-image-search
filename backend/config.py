import os

from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATA_DIR: str = os.path.join(os.path.dirname(__file__), "..", "data")
    IMAGES_DIR: str = ""
    EMBEDDINGS_DIR: str = ""
    DB_PATH: str = ""
    THUMBNAILS_DIR: str = ""

    CLIP_RETRIEVAL_MODEL: str = "ViT-B/32"
    CLIP_RERANK_MODEL: str = "ViT-L/14"

    PROMPT_TEMPLATE_MODE: str = "off"

    RETRIEVAL_TOP_K: int = 50
    RERANK_TOP_K: int = 24
    RERANK_BATCH_SIZE: int = 8

    RERANK_COLLECTION_NAME: str = "images_vitl14"

    SKIP_RERANK_ON_CPU: bool = False
    LOAD_RERANK_MODEL: bool = True

    DINOV2_MODEL: str = "facebook/dinov2-base"
    DINOV2_COLLECTION_NAME: str = "images_dinov2_b14"
    LOAD_DINOV2: bool = True

    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    FRONTEND_DIST: str = ""

    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_SEARCH_PER_MIN: int = 60
    RATE_LIMIT_SEARCH_BURST: int = 20
    RATE_LIMIT_HEAVY_PER_MIN: int = 30
    RATE_LIMIT_HEAVY_BURST: int = 10
    TRUST_FORWARDED_FOR: bool = False
    TRUSTED_PROXY_HOPS: int = 1

    THUMBNAIL_SIZE: tuple[int, int] = (256, 256)
    MAX_IMAGE_UPLOAD_MB: int = 10
    MAX_IMAGE_DIMENSION: int = 1600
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
