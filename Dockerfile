# AI Personal Task Agent - production image
#
# Build:  docker build -t ai-task-agent .
# Run:    docker run --rm -p 8501:8501 --env-file .env \
#           -v ./credentials:/app/credentials ai-task-agent
#
# The first Google sign-in needs a local browser; authenticate once on
# the host (or mount an existing token.json) before running in Docker.

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# uv for fast, locked dependency installation.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies first so source edits don't bust the layer cache.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Create the non-root user BEFORE source copies so --chown can apply.
RUN useradd --create-home appuser

# Application source (owned by the runtime user; deps stay root-owned,
# read-only is fine, and only the home directory is writable).
COPY --chown=appuser:appuser agent/ agent/
COPY --chown=appuser:appuser auth/ auth/
COPY --chown=appuser:appuser integrations/ integrations/
COPY --chown=appuser:appuser tools/ tools/
COPY --chown=appuser:appuser app.py ./

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

CMD ["uv", "run", "--no-sync", "streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]