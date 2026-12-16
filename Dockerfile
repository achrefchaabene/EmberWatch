# EmberWatch API (FastAPI): M2 smoke detection + M6 forecast endpoints, CPU only.
FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch first (about 5x smaller than the default CUDA build).
# Override with --build-arg TORCH_INDEX=https://pypi.org/simple if that index is unreachable.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX}
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt \
    # headless OpenCV: same API, no libGL / system packages needed in a server image
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir opencv-python-headless

COPY src/ src/
COPY configs/ configs/
COPY artifacts/forecast_sample.json artifacts/forecast_sample.json

# Weights are not versioned in git: mount them (see docker-compose.yml).
ENV EMBERWATCH_DETECTOR_WEIGHTS=/app/weights/m2_smoke_best.pt \
    EMBERWATCH_DEVICE=cpu \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
