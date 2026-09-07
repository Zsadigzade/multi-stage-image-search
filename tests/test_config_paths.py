import os

from config import PROJECT_ROOT, Settings, rooted


def test_a_relative_path_is_read_against_the_repository_not_the_working_directory():
    """
    The launchers do not agree on a working directory: RUN_ME.ps1 starts from the
    repository, uvicorn is run from `backend/`, and the container from `/app`. So
    IMAGES_DIR=data/val2017 in .env meant three different folders, and it failed
    silently -- the path lookup falls back to the thumbnails when the file is not
    there, so the app went on serving 256 px overlays and said nothing.
    """
    assert rooted("data/val2017") == os.path.join(PROJECT_ROOT, "data/val2017")
    assert os.path.isabs(rooted("data/val2017"))


def test_an_absolute_path_is_left_alone():
    absolute = os.path.join(PROJECT_ROOT, "data", "elsewhere")

    assert rooted(absolute) == absolute


def test_every_configured_directory_is_absolute_wherever_it_is_set_from():
    """A setting that is only correct from one directory is a setting that is wrong."""
    settings = Settings(
        IMAGES_DIR="data/val2017",
        THUMBNAILS_DIR="data/thumbnails",
        DB_PATH="data/chroma_db",
        HEATMAP_CACHE_DIR="data/heatmap_cache",
        FRONTEND_DIST="frontend/dist",
    )

    for name in (
        "IMAGES_DIR",
        "THUMBNAILS_DIR",
        "DB_PATH",
        "HEATMAP_CACHE_DIR",
        "FRONTEND_DIST",
    ):
        value = getattr(settings, name)
        assert os.path.isabs(value), f"{name} is {value!r}, which depends on the caller's cwd"


def test_both_env_files_are_read_and_the_backend_one_wins():
    """
    Which .env was in effect depended on the working directory. run_me.ps1 and the
    Dockerfile both start uvicorn from `backend/`, so `backend/.env` was the file
    being read; anything run from the repository root read the root one instead. The
    two disagree -- `backend/.env` carries LOAD_RERANK_MODEL=False -- so the same tree
    served reranked and unreranked results depending on how it was started, with
    nothing in the logs naming the file.

    `backend/.env` stays last, and therefore wins, because it is the one both
    launchers have been reading: this makes the location deterministic without
    changing which settings apply.
    """
    env_files = Settings.model_config["env_file"]

    assert all(os.path.isabs(path) for path in env_files), "an env file path depends on the cwd"
    assert [os.path.relpath(path, PROJECT_ROOT) for path in env_files] == [
        ".env",
        os.path.join("backend", ".env"),
    ]
