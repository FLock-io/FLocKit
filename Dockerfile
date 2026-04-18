# =============================================================================
# FLocKit (FLock.io) — Federated Learning Toolkit Docker Image (uv)
# =============================================================================
# Uses python:3.11-slim for cross-platform support (Mac + Linux). For GPU training
# on Linux, use a CUDA base image instead (e.g. nvidia/cuda:12.8.0-base-ubuntu22.04).
# =============================================================================

# For Mac
# FROM python:3.11-slim-bookworm
# For Linux
FROM nvidia/cuda:12.8.0-base-ubuntu22.04

# Build-time arg so CI can stamp the actual release tag without editing
# this file (e.g. ``--build-arg PRODUCT_VERSION=$(git describe --tags)``).
# Keep aligned with ``[project].version`` in pyproject.toml.
ARG PRODUCT_VERSION=1.0.0

# Legacy / friendly labels (kept for backward compatibility with any
# tooling that already greps for them).
LABEL maintainer="Ray <rui@flock.io>"
LABEL description="FLocKit - Federated Learning Toolkit with FLock SDK"
LABEL version="${PRODUCT_VERSION}"

# OCI image labels — surfaced by ``docker inspect``, ghcr.io UI,
# container registries, and supply-chain scanners. Keep aligned with
# ``constants.py`` (PRODUCT_NAME / VENDOR / HOMEPAGE) so the packaged
# image, the CLI ``--version`` output, and persisted artifact metadata
# all carry the same brand identity.
LABEL org.opencontainers.image.title="FLocKit" \
      org.opencontainers.image.description="FLocKit — production-grade federated learning toolkit for the FLock protocol." \
      org.opencontainers.image.vendor="FLock.io" \
      org.opencontainers.image.url="https://flock.io" \
      org.opencontainers.image.source="https://github.com/FLock-io/FLocKit" \
      org.opencontainers.image.documentation="https://github.com/FLock-io/FLocKit#readme" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${PRODUCT_VERSION}"

# Reduce Python output buffering and prevent .pyc file generation
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# ======================== System Dependencies ========================

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    zlib1g-dev \
    libncurses5-dev \
    libgdbm-dev \
    libnss3-dev \
    libssl-dev \
    libreadline-dev \
    libsndfile1 \
    libffi-dev \
    wget \
    libbz2-dev \
    liblzma-dev \
    ffmpeg \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ======================== Install uv ========================

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# ======================== Application Setup ========================

WORKDIR /app

# Install dependencies first (maximises Docker layer caching)
# Copy only dependency metadata to leverage caching
COPY pyproject.toml .python-version ./

# Sync runtime dependencies only (no dev deps, no editable install).
# This uses the current project metadata copied into the image.
RUN uv sync --no-dev --no-install-project

# HuggingFace authentication token (optional — set at build or runtime)
ARG HF_TOKEN=""
ENV HF_TOKEN=${HF_TOKEN}

# Copy project files
COPY main.py bootstrap.py arguments.py constants.py flockit_logger.py ./
COPY templates ./templates/
COPY assets ./assets/
COPY flock_sdk ./flock_sdk/
COPY data ./data/

# Run as non-root user for security
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

# Expose the FLock SDK server port
EXPOSE 5000/tcp

# Entry point — use uv run so the venv is activated automatically
ENTRYPOINT ["uv", "run", "python", "main.py"]

# Default configuration can be overridden via FLOCKIT_CONF.
ENV FLOCKIT_CONF=templates/time_series_prediction/glucose_prediction/configs/glucose_prediction.yaml
CMD []
