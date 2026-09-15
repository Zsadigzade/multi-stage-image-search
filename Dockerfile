# syntax=docker/dockerfile:1
#
# One image, two targets: `docker compose up` locally on :8000, Hugging Face
# Spaces on :7860. What is verified locally is what ships.
#
# The 5 000-image index (82 MB) and CLIP weights (338 MB) are baked in, so a cold
# start opens a local file instead of waiting on a CDN.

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

# git is needed only to install CLIP (no PyPI release); kept in a throwaway stage
# so the toolchain never reaches the final image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# CPU wheels explicitly — the default index resolves torch to the CUDA build.
# Versions pinned: the image is a deployment artifact, and the README numbers were
# measured against these.
RUN pip install --upgrade pip \
 && pip install torch==2.13.0 torchvision==0.28.0 \
      --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt


# ---------------------------------------------------------------------------
# Stage 3 — runtime
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# libgl1/libglib2.0-0: opencv links them at import time. The headless wheel would
# drop them, but the dev venv has the GUI build and installing both leaves two
# packages owning `cv2`. curl is for HEALTHCHECK.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

# Spaces runs containers as UID 1000 with only /home/user writable; matching that
# locally exercises the same permissions instead of hiding write failures behind root.
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY --from=deps --chown=user:user /opt/venv /opt/venv

RUN mkdir -p $HOME/app
WORKDIR $HOME/app

# Bake the model weights in (ViT-B/32 338 MB, ViT-L/14 890 MB, DINOv2 ~330 MB).
# Downloading at boot would put a CDN round trip in front of every cold start and
# can outlast the healthcheck grace period.
RUN python -c "import clip; clip.load('ViT-B/32', device='cpu')"
RUN python -c "import clip; clip.load('ViT-L/14', device='cpu')"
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

# The measured results the API serves: score anchors and both heatmap-localisation
# files with their controls. TWO localisation files, one per query modality —
# shipping only the text one leaves image-query maps quoting no hit rate.
COPY --chown=user:user reports/metrics/runs/score-anchors.json ./reports/metrics/runs/
COPY --chown=user:user reports/metrics/runs/heatmap-localisation.json ./reports/metrics/runs/
COPY --chown=user:user reports/metrics/runs/dino-saliency-localisation.json ./reports/metrics/runs/

# Fail the build if the index arrived as git-lfs pointer files rather than data.
# On Hugging Face the index lives in the Space repo under git-lfs; if it was never
# smudged, chroma.sqlite3 is ~130 bytes of pointer text and Chroma opens it fine —
# the container starts, the healthcheck passes, and the Space serves an empty index.
# No symptom until someone searches, so catch it here where it is loud. Thresholds
# sit far below the real sizes (5 000 thumbnails, ~15 MB sqlite).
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
# TRUST_FORWARDED_FOR: Spaces terminates TLS in front of the container, so
#   X-Forwarded-For is the only client distinguisher; Compose sets it False where
#   there is no proxy and the header would be caller-controlled.
# CORS_ORIGINS is empty because the SPA is served from this same origin.
# HF_HUB_OFFLINE: the weights are baked in, but transformers revalidates them over
#   the network on every load. Measured with `--network none`: startup 14.0 s -> 64.5 s
#   (hub retries with backoff before using its cache), and the 90 s start-period then
#   turns a working image into a restart loop. Offline makes boot deterministic and a
#   broken cache loud instead of slow.
ENV PORT=7860 \
    TRUST_FORWARDED_FOR=True \
    CORS_ORIGINS=[] \
    # Adopted 2026-09-07 under the rule pre-registered in ab4c677. Costs 1.9 GB
    # resident and ~155 ms/query of text encoding.
    LOAD_RERANK_MODEL=True \
    HF_HUB_OFFLINE=1

EXPOSE 7860

# start-period covers model load and the ChromaDB open (~3 s cold, with headroom
# for a throttled core).
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS "http://localhost:${PORT}/api/health" || exit 1

WORKDIR $HOME/app/backend
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
