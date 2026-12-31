# Backend image for the AI Analyst API (FastAPI + agent).
#
# Build:  docker build -t ai-analyst-api .
# Run:    docker compose up --build        (with the database)

FROM python:3.12-slim

# Python/uv settings: no .pyc clutter at runtime, logs straight to the console,
# copy packages into the venv (works across Docker layers)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

RUN pip install --no-cache-dir uv

WORKDIR /app

# 1. Dependencies first (this layer is cached until pyproject.toml / uv.lock change)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Application code (only what the API needs)
COPY agent/ ./agent/
COPY api/ ./api/
COPY semantic/ ./semantic/

# 3. Run as a non-root user
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

# Hosting platforms set $PORT; default to 8000 locally
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=4)"

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
