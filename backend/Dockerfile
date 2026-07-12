FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Bake MobileNetV2 weights into the image so cold starts don't download them.
RUN python -c "from torchvision import models; models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1, progress=False)"

COPY src/ src/

ENV PYTHONPATH=/app
ENV ENVIRONMENT=production

CMD uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT:-8080}
