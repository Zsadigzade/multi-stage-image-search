# syntax=docker/dockerfile:1
#
# One image, two targets: `docker compose up` locally on :8000, and Hugging Face
# Spaces on :7860. The thing that gets verified locally is therefore the thing
# that ships.
#
# The 5 000-image index (82 MB) and the CLIP weights (338 MB) are both baked in,
# so a cold start opens a local file instead of waiting on a CDN. A Space stops
# when idle and restarts on the next visitor, which makes cold start the common
# case rather than the rare one.

# ---------------------------------------------------------------------------
# Stage 1 — build the React bundle
# ---------------------------------------------------------------------------
FROM node:20-slim AS frontend

WORKDIR /build

# Manifests first so a source-only change does not re-run npm ci.
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build


# ---------------------------------------------------------------------------
# Stage 2 — Python dependencies, built into a venv we can copy out
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS deps

# git is needed only to install CLIP, which has no PyPI release. Keeping it in a
# throwaway stage means the compiler toolchain never reaches the final image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# CPU wheels, explicitly. The default index resolves torch to the CUDA build:
# several GB of libraries for a container that has no GPU.
#
# Pinned because the image is a deployment artifact: an unpinned rebuild months
# from now silently ships a different inference stack than the one the accuracy
# numbers in README.md were measured on. These are the versions the smoke test
# passed against.
RUN pip install --upgrade pip \
 && pip install torch==2.13.0 torchvision==0.28.0 \
      --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt


# ---------------------------------------------------------------------------
# Stage 3 — runtime
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# libgl1/libglib2.0-0: opencv-python links against them at import time, even
# though this code only calls resize and applyColorMap. The headless wheel would
# drop them, but the development venv has the GUI build and installing both
# leaves two packages owning `cv2`.
# curl: used by HEALTHCHECK only.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as UID 1000 with only /home/user writable.
# Matching that here means the local run exercises the same permissions as the
# deployed one, instead of hiding a write failure behind root.
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY --from=deps --chown=user:user /opt/venv /opt/venv

RUN mkdir -p $HOME/app
WORKDIR $HOME/app

# Bake the ViT-B/32 weights into the image (338 MB, cached under $HOME/.cache).
# Downloading at boot instead would put a CDN round trip in front of every cold
# start and can outlast the platform's healthcheck grace period.
RUN python -c "import clip; clip.load('ViT-B/32', device='cpu')"

# The rerank tower, 890 MB. Same argument as above: a cold start on a Space that
# stops when idle should not begin with a CDN round trip.
RUN python -c "import clip; clip.load('ViT-L/14', device='cpu')"

# And DINOv2 (~330 MB), for exactly the same reason. It answers every image query
# and draws every image-query saliency map, and there is no CLIP fallback on those
# paths by design: if the weights are not here, _load_image_space catches the
# download failure and the container serves 503 to every image query for the rest
# of its life, having started clean and passed its healthcheck. The argument that
# baked CLIP applies with more force here, because this failure is silent.
RUN python - <<'PY'
from transformers import AutoImageProcessor, AutoModel
AutoImageProcessor.from_pretrained('facebook/dinov2-base')
AutoModel.from_pretrained('facebook/dinov2-base')
PY

COPY --chown=user:user backend/ ./backend/

# The index and the images it points at. data/images/ is intentionally absent:
# its 5 000 files were byte-identical to the thumbnails, and the API falls back
# to the thumbnail when no full-resolution copy exists.
COPY --chown=user:user data/chroma_db/ ./data/chroma_db/
COPY --chown=user:user data/thumbnails/ ./data/thumbnails/

# The measured results the API serves: the score anchors behind every result bar and
# the heatmap localisation figures shown with their controls. backend/score_scale.py
# and backend/heatmap_quality.py read these paths, and report null if they are absent.
#
# There are TWO localisation files, one per query modality. Shipping only the text
# one leaves an image query's map quoting no hit rate at all, while the text one
# quotes its own -- the same feature silently present or absent depending on how you
# searched.
COPY --chown=user:user reports/metrics/runs/score-anchors.json ./reports/metrics/runs/
COPY --chown=user:user reports/metrics/runs/heatmap-localisation.json ./reports/metrics/runs/
COPY --chown=user:user reports/metrics/runs/dino-saliency-localisation.json ./reports/metrics/runs/

# Fail the build if the index arrived as git-lfs pointer files rather than data.
#
# On Hugging Face the index lives in the Space repo under git-lfs, and the build
# context is that repo. If lfs has not smudged — a missing .gitattributes, a
# checkout that skipped lfs, a quota problem — then chroma.sqlite3 is ~130 bytes
# of pointer text and the thumbnail directory is a pile of the same. Chroma opens
# it without complaint, the container starts, the healthcheck passes, and the
# Space serves an empty index to everyone who visits.
#
# That failure has no symptom until someone searches, so it is caught here where
# it is loud. Thresholds are deliberately far below the real sizes (5 000
# thumbnails, ~15 MB of sqlite) so growing the corpus never trips them.
RUN set -eu; \
    db="$HOME/app/data/chroma_db/chroma.sqlite3"; \
    bytes=$(wc -c < "$db"); \
    if [ "$bytes" -lt 1048576 ]; then \
      echo "FATAL: $db is ${bytes} bytes."; \
      echo "That is a git-lfs pointer, not a database. The build context has no index."; \
      exit 1; \
    fi; \
    count=$(find "$HOME/app/data/thumbnails" -type f -name '*.jpg' | wc -l); \
    if [ "$count" -lt 1000 ]; then \
      echo "FATAL: only ${count} thumbnails in the build context."; \
      exit 1; \
    fi; \
    echo "index check: ${bytes} bytes of sqlite, ${count} thumbnails"

COPY --from=frontend --chown=user:user /build/dist ./frontend/dist

# PORT is what the platform sets; 7860 is the Spaces default.
# TRUST_FORWARDED_FOR: Spaces terminates TLS in front of the container, so every
#   request arrives from the same socket peer and X-Forwarded-For is the only
#   thing that distinguishes clients. Compose overrides it to False, where there
#   is no proxy and the header would be caller-controlled.
# CORS_ORIGINS is empty because the SPA is served from this same origin.
# HF_HUB_OFFLINE: the DINOv2 weights are baked in above, but transformers still
#   revalidates them against huggingface.co on every load. Measured with
#   `docker run --network none`: startup goes from 14.0 s to 64.5 s, because
#   huggingface_hub retries the HEAD with backoff before falling back to the cache it
#   already has. The healthcheck's start-period is 90 s, so a slower core or one more
#   retry turns a working image into a restart loop. Offline makes the boot
#   deterministic and, if the cache is ever incomplete, loud instead of slow.
ENV PORT=7860 \
    TRUST_FORWARDED_FOR=True \
    CORS_ORIGINS=[] \
    # Adopted 2026-09-07 under the rule pre-registered in ab4c677: primary
    #   endpoint +1.58 pp CI [+0.43, +2.77], caption R@1 +4.88 pp. It costs 1.9 GB
    #   resident, a 4.8 GB peak while loading, and about 155 ms of ViT-L/14 text
    #   encoding on every query. reports/metrics/vitl14-rerank.md.
    LOAD_RERANK_MODEL=True \
    HF_HUB_OFFLINE=1

EXPOSE 7860

# start-period covers model load and the ChromaDB open (~3 s cold, with headroom
# for a throttled shared core).
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS "http://localhost:${PORT}/api/health" || exit 1

WORKDIR $HOME/app/backend
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
