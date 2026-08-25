"""
Tests for how the deployed container serves things the dev setup got for free.

In development Vite serves the SPA on :5173 and proxies /api and /media to the
backend on :8000. In the container there is one process and one port, so the
backend has to serve the built SPA itself — and the result URLs have to point at
files that actually exist, which is not the same set of files it used to be.
"""
import os

import pytest

import backend.app as appmod

# `settings` via backend.app: app.py imports the bare `config` module, so
# backend.config would be a different Settings instance and patching it would
# have no effect on the code under test.
from backend.app import _result_to_out, settings
from backend.search_engine import SearchResult


def _result(filename="dummy.jpg"):
    return SearchResult(
        image_id="dummy",
        filename=filename,
        filepath="",
        retrieval_score=0.9,
        rerank_score=0.85,
        thumbnail_url=f"/media/thumbnails/{filename}",
    )


# ---------------------------------------------------------------------------
# URL construction
# ---------------------------------------------------------------------------


def test_full_url_points_at_thumbnails_when_no_full_image_exists(tmp_path, monkeypatch):
    """
    data/images/ is gone in the deployed build — the 5 000 files in it were
    byte-identical to the thumbnails. full_url must degrade to the file that is
    actually on disk instead of emitting a URL that 404s.
    """
    images = tmp_path / "images"
    thumbs = tmp_path / "thumbnails"
    images.mkdir()
    thumbs.mkdir()
    (thumbs / "dummy.jpg").write_bytes(b"x")

    monkeypatch.setattr(settings, "IMAGES_DIR", str(images))
    monkeypatch.setattr(settings, "THUMBNAILS_DIR", str(thumbs))

    out = _result_to_out(_result())

    assert out.thumbnail_url == "/media/thumbnails/dummy.jpg"
    assert out.full_url == "/media/thumbnails/dummy.jpg"


def test_full_url_prefers_full_image_when_one_exists(tmp_path, monkeypatch):
    """Keeping a real full-res set working matters if the corpus is re-imported."""
    images = tmp_path / "images"
    thumbs = tmp_path / "thumbnails"
    images.mkdir()
    thumbs.mkdir()
    (images / "dummy.jpg").write_bytes(b"full")
    (thumbs / "dummy.jpg").write_bytes(b"thumb")

    monkeypatch.setattr(settings, "IMAGES_DIR", str(images))
    monkeypatch.setattr(settings, "THUMBNAILS_DIR", str(thumbs))

    out = _result_to_out(_result())

    assert out.thumbnail_url == "/media/thumbnails/dummy.jpg"
    assert out.full_url == "/media/images/dummy.jpg"


def test_thumbnail_url_falls_back_to_full_image(tmp_path, monkeypatch):
    images = tmp_path / "images"
    thumbs = tmp_path / "thumbnails"
    images.mkdir()
    thumbs.mkdir()
    (images / "dummy.jpg").write_bytes(b"full")

    monkeypatch.setattr(settings, "IMAGES_DIR", str(images))
    monkeypatch.setattr(settings, "THUMBNAILS_DIR", str(thumbs))

    out = _result_to_out(_result())

    assert out.thumbnail_url == "/media/images/dummy.jpg"
    assert out.full_url == "/media/images/dummy.jpg"


# ---------------------------------------------------------------------------
# Media mounts
# ---------------------------------------------------------------------------


def test_missing_media_directory_does_not_raise(tmp_path, caplog):
    """
    StaticFiles validates its directory in the constructor and raises
    RuntimeError. Mounting unconditionally therefore turns a media folder that
    could not be created — a read-only filesystem, say — into a backend that
    refuses to start at import time.
    """
    missing = str(tmp_path / "nope")

    with caplog.at_level("WARNING"):
        appmod._mount_media("/media/probe-missing", missing, "probe_missing")

    assert not [r for r in appmod.app.routes if getattr(r, "name", None) == "probe_missing"]
    assert any("does not exist" in rec.message for rec in caplog.records)


def test_existing_media_directory_is_mounted(tmp_path):
    present = tmp_path / "present"
    present.mkdir()

    appmod._mount_media("/media/probe-present", str(present), "probe_present")

    mounted = [r for r in appmod.app.routes if getattr(r, "name", None) == "probe_present"]
    assert len(mounted) == 1
    appmod.app.routes.remove(mounted[0])


# ---------------------------------------------------------------------------
# SPA mount
# ---------------------------------------------------------------------------


def test_spa_mount_is_registered_only_when_a_build_exists():
    """
    A missing frontend/dist must not crash the backend — the dev workflow runs
    the backend alone all the time. It should just mean no SPA route.
    """
    from starlette.routing import Mount

    dist_exists = os.path.isdir(settings.FRONTEND_DIST) and os.path.isfile(
        os.path.join(settings.FRONTEND_DIST, "index.html")
    )
    spa_mounts = [
        r for r in appmod.app.routes if isinstance(r, Mount) and r.name == "spa"
    ]

    assert bool(spa_mounts) == dist_exists


def test_api_routes_win_over_the_spa_mount(client):
    """
    The SPA is mounted at "/", which matches everything. If it were registered
    before the API routes it would swallow them and every endpoint would return
    index.html with a 200 — the worst possible failure, because it looks alive.
    """
    resp = client.get("/api/health")

    assert resp.status_code == 200
    assert resp.json()["indexed_images"] == 1
    assert "text/html" not in resp.headers.get("content-type", "")


@pytest.mark.skipif(
    not os.path.isfile(
        os.path.join(settings.FRONTEND_DIST, "index.html")
    ),
    reason="frontend not built; run `npm run build` in frontend/",
)
def test_spa_root_serves_index_html(client):
    resp = client.get("/")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "<div id=\"root\"" in resp.text or "<div id=root" in resp.text
