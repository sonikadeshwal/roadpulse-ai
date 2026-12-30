FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY cv-engine/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY cv-engine/cv_engine /app/cv_engine
COPY best.pt /app/best.pt

ENV PYTHONPATH=/app
ENV YOLO_WEIGHTS_PATH=/app/best.pt

EXPOSE 8000
CMD ["uvicorn", "cv_engine.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
