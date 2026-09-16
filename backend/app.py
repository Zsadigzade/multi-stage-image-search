import logging
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(__file__))
import engine_state
import ratelimit
from config import ENV_FILES, settings
from retrieval_engine import RetrievalEngine
from routes import images_router, retrieval_router, system_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

try:
    logs_dir = os.path.join(os.path.dirname(__file__), "..", "logs")
    os.makedirs(logs_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(logs_dir, "backend.log"))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(file_handler)
except OSError as exc:
    logger.warning(f"File logging disabled ({exc}); logging to stdout only.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Name the files, because which of them was read used to depend on the working
    # directory and nothing said so. The two disagree about whether stage 2 reranks.
    logger.info(
        "Config from %s",
        ", ".join(ENV_FILES) if ENV_FILES else "defaults only (no .env found)",
    )
    logger.info("Loading search engine ...")
    engine = RetrievalEngine()
    engine_state.set_engine(engine)
    logger.info(f"Server ready. Index contains {engine.get_index_size()} images.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Multi-Stage Image Retrieval API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

ratelimit.configure_from_settings(settings)
app.add_middleware(ratelimit.RateLimitMiddleware)


def _mount_media(url_path: str, directory: str, name: str) -> None:
    if os.path.isdir(directory):
        app.mount(url_path, StaticFiles(directory=directory), name=name)
    else:
        logger.warning(f"{directory} does not exist, so {url_path} will return 404.")


_mount_media("/media/images", settings.IMAGES_DIR, "images")
_mount_media("/media/thumbnails", settings.THUMBNAILS_DIR, "thumbnails")

app.include_router(retrieval_router)
app.include_router(images_router)
app.include_router(system_router)

_spa_index = os.path.join(settings.FRONTEND_DIST, "index.html")
if os.path.isfile(_spa_index):
    app.mount("/", StaticFiles(directory=settings.FRONTEND_DIST, html=True), name="spa")
    logger.info(f"Serving the built frontend from {settings.FRONTEND_DIST}")
else:
    logger.info(
        f"No frontend build at {settings.FRONTEND_DIST}, serving the API only. "
        "Run `npm run build` in frontend/ to serve the SPA from here."
    )
