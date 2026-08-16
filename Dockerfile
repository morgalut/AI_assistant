# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install uv only in the builder stage.
RUN pip install --no-cache-dir uv

# Copy dependency metadata first for better Docker layer caching.
COPY pyproject.toml uv.lock* ./

# Create the production virtual environment without installing the project yet.
RUN uv sync --frozen --no-dev --no-install-project


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8000

WORKDIR /app

# Run the service as a non-root user.
RUN groupadd --system app \
    && useradd --system --gid app --create-home app

# Copy the virtual environment prepared by the builder.
COPY --from=builder /app/.venv /app/.venv

# Copy only runtime project files.
COPY --chown=app:app app ./app
COPY --chown=app:app config ./config

# The golden-case PDFs are used by the documented local review request.
COPY --chown=app:app data ./data

USER app

EXPOSE 8000

# Liveness only. Uses the Python standard library, so curl is not required.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]