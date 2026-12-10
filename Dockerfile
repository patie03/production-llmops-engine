# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------- stage 1: build
FROM python:3.11-slim AS builder
RUN pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# 1) dependencies only (cached layer), no dev tools (pytest) in production
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# 2) bake the ONNX embedding model into the image -> no download at start-up
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV EMBEDDING_CACHE_DIR=/models
RUN /app/.venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}', cache_dir='/models')"

# ---------------------------------------------------------------- stage 2: runtime
FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    EMBEDDING_CACHE_DIR=/models \
    HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=1 \
    PORT=8000

# non-root user (audit Bug 4)
RUN groupadd --system appuser && useradd --system --gid appuser --home /app --shell /usr/sbin/nologin appuser
WORKDIR /app

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /models /models
COPY --chown=appuser:appuser src ./src

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request,sys; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4); sys.exit(0)" || exit 1

# shell form so $PORT (set by Render/Railway) is expanded
CMD uvicorn src.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips="*"
