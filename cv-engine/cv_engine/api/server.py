"""FastAPI Inference Server for RoadPulse CV Engine."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from cv_engine.data.cleaning_pipeline import RoadDataPipeline
from cv_engine.domain.models import InferenceBackend
from cv_engine.inference.lidar_analyzer import LiDARAnalyzer
from cv_engine.inference.resnet_classifier import ResNetDistressClassifier
from cv_engine.inference.yolo_engine import YOLOInferenceEngine

WEIGHTS_PATH = Path(os.getenv("YOLO_WEIGHTS_PATH", "/app/best.pt"))
if not WEIGHTS_PATH.exists():
    WEIGHTS_PATH = Path(__file__).resolve().parents[3] / "best.pt"

ONNX_PATH = Path(os.getenv("YOLO_ONNX_PATH", str(WEIGHTS_PATH.with_suffix(".onnx"))))

app = FastAPI(title="RoadPulse CV Inference Engine", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: Optional[YOLOInferenceEngine] = None
_resnet = ResNetDistressClassifier()
_lidar = LiDARAnalyzer()


def get_engine() -> YOLOInferenceEngine:
    global _engine
    if _engine is None:
        backend = (
            InferenceBackend.ONNXRUNTIME
            if ONNX_PATH.exists()
            else InferenceBackend.PYTORCH
        )
        _engine = YOLOInferenceEngine(
            weights_path=WEIGHTS_PATH if WEIGHTS_PATH.exists() else None,
            onnx_path=ONNX_PATH if ONNX_PATH.exists() else None,
            backend=backend,
        )
    return _engine


class LiDARSimRequest(BaseModel):
    pothole1_depth_mm: float = 60.0
    pothole2_depth_mm: float = 30.0


@app.get("/health")
def health() -> Dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "service": "cv-engine",
        "backend": engine.backend.value,
        "model_loaded": engine.is_loaded,
        "weights_path": str(WEIGHTS_PATH),
    }


@app.post("/v1/detect")
async def detect_road_damage(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    enhance_clahe: bool = Form(False),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image payload")

    try:
        img = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    if enhance_clahe:
        img = RoadDataPipeline.apply_clahe_asphalt(img)

    engine = get_engine()
    result = engine.predict(img, conf_threshold=conf)
    surface_condition, surface_conf = _resnet.classify(img)

    payload = result.to_dict()
    payload["surface_condition"] = {
        "label": surface_condition,
        "confidence": round(surface_conf, 4),
    }
    return payload


@app.post("/v1/lidar-sim")
def run_lidar_simulation(req: LiDARSimRequest) -> Dict[str, Any]:
    return _lidar.simulate_road_scan(
        pothole1_depth_mm=req.pothole1_depth_mm,
        pothole2_depth_mm=req.pothole2_depth_mm,
    )
