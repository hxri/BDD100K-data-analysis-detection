# ============================================================
# BDD100K Data Analysis Container
# ============================================================
# Multi-stage build: keeps the final image lean by separating
# dependency installation from the application code.
# ============================================================

# ---------- Stage 1: base with system deps ----------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# ---------- Stage 2: install Python deps ----------
FROM base AS deps

WORKDIR /install
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --target=/install/packages -r requirements.txt

# ---------- Stage 3: final image ----------
FROM base AS final

WORKDIR /app

# Copy installed packages from deps stage
COPY --from=deps /install/packages /usr/local/lib/python3.11/site-packages/

# Copy application code
COPY src/         /app/src/
COPY dashboard/   /app/dashboard/
COPY main.py      /app/main.py

# Create directories for data mount and outputs
RUN mkdir -p /data/bdd100k /outputs

# Make outputs writable
VOLUME ["/data/bdd100k", "/outputs"]

# Environment variables with sensible defaults
ENV ANALYSIS_OUTPUTS=/outputs \
    BDD_DATA_ROOT=/data/bdd100k

# Add src to PYTHONPATH so imports work
ENV PYTHONPATH=/app/src:$PYTHONPATH

# Expose Streamlit default port
EXPOSE 8501

# Default: run full analysis pipeline
# Override CMD to launch dashboard instead:
#   docker run ... bdd100k-analysis streamlit run dashboard/app.py
CMD ["python", "main.py", \
     "--data-root", "/data/bdd100k", \
     "--output-dir", "/outputs"]
