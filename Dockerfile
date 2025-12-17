# ==============================================================================
# Multi-stage Dockerfile para IMDB Sentiment Analysis API
# Optimizado para tamaño mínimo usando PyTorch CPU-only (~1.5GB)
#
# MANTENIBILIDAD:
# - Las dependencias se mantienen en pyproject.toml (single source of truth)
# - El Dockerfile genera requirements.txt internamente con uv export
# - Completamente autónomo: solo necesita pyproject.toml y uv.lock
# ==============================================================================

# Stage 1: Builder - Instala dependencias con PyTorch CPU-only
FROM python:3.13-slim-bookworm AS builder

# Instalar uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Crear virtualenv
RUN uv venv .venv

# Copiar archivos de dependencias (pyproject.toml + uv.lock)
COPY pyproject.toml uv.lock ./

# 1. Generar requirements.txt desde el lockfile (sin dev dependencies)
RUN uv export --no-dev --no-hashes -o requirements.txt

# 2. Instalar PyTorch CPU-only PRIMERO (evita dependencias CUDA ~4GB)
RUN . .venv/bin/activate && \
    uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Instalar resto de dependencias (filtrando nvidia/triton/torch)
RUN . .venv/bin/activate && \
    grep -v -E "^(nvidia-|triton|torch)" requirements.txt > requirements-filtered.txt && \
    uv pip install -r requirements-filtered.txt

# ==============================================================================
# Stage 2: Runtime - Imagen final mínima
# ==============================================================================
FROM python:3.13-slim-bookworm AS runtime

LABEL maintainer="ignacio"
LABEL description="IMDB Sentiment Analysis API with Semantic Search"

WORKDIR /app

# Copiar solo el virtualenv desde builder
COPY --from=builder /app/.venv /app/.venv

# Copiar código fuente y artefactos
COPY src/ ./src/
COPY artifacts/ ./artifacts/

# Configurar PATH para usar el virtualenv
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
