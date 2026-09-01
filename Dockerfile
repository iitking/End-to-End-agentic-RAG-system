# ==============================================================================
# Production Multi-Stage Dockerfile for End-to-End Agentic RAG System
# ==============================================================================

FROM python:3.12-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies into wheel cache
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Final Runtime Container
FROM python:3.12-slim AS runner

WORKDIR /app

# Install minimal runtime shared libraries (for PyMuPDF & SQLite)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed site-packages from builder
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source code and sample data
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY data/raw/ ./data/raw/
COPY requirements.txt .env.example ./

# Create runtime directories for data persistence
RUN mkdir -p data/vector_store data/processed eval_results logs

# Security: Create non-root user and assign permissions
RUN useradd -m -u 1001 appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
