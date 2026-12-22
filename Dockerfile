# EmberWatch API (FastAPI): M2 ONNX smoke detection + M6 forecast endpoints, CPU only.
FROM python:3.11-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Optional PyTorch + Ultralytics + SAHI fallback for .pt checkpoints (default: lightweight ONNX Runtime).
ARG INSTALL_TORCH=false
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN if [ "$INSTALL_TORCH" = "true" ]; then \
        pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX} \
        && pip install --no-cache-dir ultralytics sahi \
        && pip uninstall -y opencv-python \
        && pip install --no-cache-dir opencv-python-headless; \
    fi

COPY src/ src/
COPY configs/ configs/
COPY artifacts/forecast_sample.json artifacts/forecast_sample.json

# Weights are not versioned in git: mount m2_fp32.onnx (or m2_smoke_best.pt with INSTALL_TORCH=true).
ENV EMBERWATCH_DETECTOR_WEIGHTS=/app/weights/m2_fp32.onnx \
    EMBERWATCH_DEVICE=cpu \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
