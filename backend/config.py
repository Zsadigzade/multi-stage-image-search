import os
from pydantic_settings import BaseSettings
from pydantic import field_validator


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

    # Search settings
    RETRIEVAL_TOP_K: int = 50       # Candidates from ChromaDB
    RERANK_TOP_K: int = 10          # Final results after reranking
    RERANK_BATCH_SIZE: int = 8      # Lower = less RAM, 8 safe for CPU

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


settings = Settings()

# Ensure directories exist at import time
for d in [settings.IMAGES_DIR, settings.EMBEDDINGS_DIR, settings.DB_PATH, settings.THUMBNAILS_DIR, settings.HEATMAP_CACHE_DIR]:
    os.makedirs(d, exist_ok=True)
