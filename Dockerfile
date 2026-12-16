# =============================================================================
# Production Dockerfile for Pedestrian Crossing Intention Prediction Server
# Optimized for Cloud (Railway / Render / Fly.io) & Local Docker Deployments
# =============================================================================

FROM python:3.10-slim AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    HOST=0.0.0.0 \
    TF_CPP_MIN_LOG_LEVEL=2

# Install minimal system dependencies for OpenCV & scientific libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (CPU-optimized TensorFlow & headless OpenCV for fast cloud builds)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "numpy>=1.20.0,<1.24.0" \
      "scipy>=1.7.0,<1.11.0" \
      "tensorflow-cpu==2.10.1" \
      "scikit-learn>=1.0.0,<1.3.0" \
      "opencv-python-headless>=4.5.0,<4.12.0" \
      "Pillow>=8.0.0" \
      "PyYAML>=5.4.0" \
      "matplotlib>=3.3.0" \
      "wget>=3.2" \
      "numba>=0.53.0" \
      "cryptography"

# Copy application source code, models, static dashboard assets, and dataset caches
COPY . /app

RUN mkdir -p /app/JAAD/data_cache /app/PIE/data_cache /app/NUSCENES/data_cache /app/CITYSCAPES/data_cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT}/api/health || exit 1

# Dynamically binds to 0.0.0.0:$PORT (supports Railway, Render, Fly.io, and Docker)
CMD ["python", "-u", "dashboard.py"]
