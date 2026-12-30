"""Distributed Apache Kafka CV Inference Worker.

Consumes raw road frame jobs from `road.frames.raw`, executes YOLOv8/ONNX +
ResNet severity inference, and publishes structured results to `road.detections.completed`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any, Dict
import numpy as np
from PIL import Image

from cv_engine.domain.models import InferenceBackend
from cv_engine.inference.resnet_classifier import ResNetDistressClassifier
from cv_engine.inference.yolo_engine import YOLOInferenceEngine

KAFKA_BROKERS = os.getenv("KAFKA_BROKERS", "localhost:9092")
RAW_TOPIC = os.getenv("KAFKA_RAW_TOPIC", "road.frames.raw")
RESULT_TOPIC = os.getenv("KAFKA_RESULT_TOPIC", "road.detections.completed")
GROUP_ID = os.getenv("KAFKA_GROUP_ID", "cv-inference-workers")


def process_frame_message(
    payload: Dict[str, Any],
    engine: YOLOInferenceEngine,
    resnet: ResNetDistressClassifier,
) -> Dict[str, Any]:
    """Process a single Kafka frame job payload into a detection event."""
    job_id = payload["jobId"]
    conf = float(payload.get("conf", 0.25))
    img_bytes = base64.b64decode(payload["imageBase64"])
    img = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

    result = engine.predict(img, conf_threshold=conf)
    surface_label, surface_conf = resnet.classify(img)

    out = result.to_dict()
    out["jobId"] = job_id
    out["status"] = "COMPLETED"
    out["surface_condition"] = {"label": surface_label, "confidence": round(surface_conf, 4)}
    return out


def run_worker() -> None:
    from kafka import KafkaConsumer, KafkaProducer  # type: ignore[import-untyped]

    weights = Path(os.getenv("YOLO_WEIGHTS_PATH", "/app/best.pt"))
    onnx = Path(os.getenv("YOLO_ONNX_PATH", "/app/best.onnx"))
    backend = InferenceBackend.ONNXRUNTIME if onnx.exists() else InferenceBackend.PYTORCH

    engine = YOLOInferenceEngine(
        weights_path=weights if weights.exists() else None,
        onnx_path=onnx if onnx.exists() else None,
        backend=backend,
    )
    engine.warmup(runs=2)
    resnet = ResNetDistressClassifier()

    consumer = KafkaConsumer(
        RAW_TOPIC,
        bootstrap_servers=KAFKA_BROKERS.split(","),
        group_id=GROUP_ID,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        auto_offset_reset="latest",
    )
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKERS.split(","),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    running = True

    def _stop(*_args: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    print(f"[cv-worker] Listening on {RAW_TOPIC} via {KAFKA_BROKERS} (backend={engine.backend.value})")
    try:
        for msg in consumer:
            if not running:
                break
            try:
                event = process_frame_message(msg.value, engine, resnet)
                producer.send(RESULT_TOPIC, value=event)
                producer.flush()
            except Exception as exc:
                err_event = {
                    "jobId": msg.value.get("jobId", "unknown"),
                    "status": "FAILED",
                    "error": str(exc),
                }
                producer.send(RESULT_TOPIC, value=err_event)
                producer.flush()
    finally:
        consumer.close()
        producer.close()
        sys.exit(0)


if __name__ == "__main__":
    run_worker()
