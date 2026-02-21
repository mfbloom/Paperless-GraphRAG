# syntax=docker/dockerfile:1

# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM ghcr.io/astral-sh/uv:latest AS uv
FROM python:3.12-alpine AS builder

# Bring in the uv binary
COPY --from=uv /uv /usr/local/bin/uv

# Build dependencies for C/C++ extensions (spaCy, tiktoken, pypdfium2, …)
RUN apk add --no-cache gcc musl-dev g++ libffi-dev

WORKDIR /app

# Copy lock files first for layer-cache efficiency
COPY pyproject.toml uv.lock ./

# Copy source so uv can build the local graphrag package
COPY src/ src/

# Install into .venv — no dev extras, install graphrag as a proper wheel
RUN uv sync \
      --frozen \
      --no-dev \
      --no-editable \
      --compile-bytecode


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.12-alpine AS runtime

# Runtime shared libraries required by spaCy's Cython extensions
RUN apk add --no-cache libstdc++ libgcc

# Non-root user
RUN adduser -D graphrag

WORKDIR /app

# Copy only the installed virtualenv — no source code needed at runtime
COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER graphrag

EXPOSE 8080

# Default: run the API server.
# Override with any other entry point, e.g.:
#   docker run graphrag:latest graphrag-setup
#   docker run graphrag:latest graphrag-index all
CMD ["graphrag-server"]
