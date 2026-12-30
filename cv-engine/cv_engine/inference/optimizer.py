"""Model Optimization & Benchmarking CLI (PyTorch -> ONNX Runtime).

Exports YOLOv8 weights (best.pt) to ONNX (best.onnx) with dynamic/static shapes
and benchmarks PyTorch vs ONNX Runtime inference latency (p50, p95, FPS).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict
import numpy as np

from cv_engine.domain.models import InferenceBackend
from cv_engine.inference.yolo_engine import YOLOInferenceEngine


def export_yolo_to_onnx(weights_path: Path, imgsz: int = 640, simplify: bool = True) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    exported = model.export(format="onnx", imgsz=imgsz, simplify=simplify, opset=17)
    return Path(exported)


def benchmark_engine(engine: YOLOInferenceEngine, runs: int = 20, img_size: int = 640) -> Dict[str, float]:
    engine.warmup(runs=3)
    rng = np.random.default_rng(42)
    dummy = rng.integers(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        engine.predict(dummy, conf_threshold=0.25, use_cache=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    mean_ms = float(arr.mean())
    return {
        "runs": runs,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark YOLOv8 PyTorch vs ONNX Runtime")
    parser.add_argument("--weights", type=Path, default=Path("best.pt"), help="Path to best.pt")
    parser.add_argument("--runs", type=int, default=20, help="Benchmark iterations")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    args = parser.parse_args()

    onnx_path = export_yolo_to_onnx(args.weights, imgsz=args.imgsz)
    pt_engine = YOLOInferenceEngine(weights_path=args.weights, backend=InferenceBackend.PYTORCH)
    ort_engine = YOLOInferenceEngine(onnx_path=onnx_path, backend=InferenceBackend.ONNXRUNTIME)

    pt_stats = benchmark_engine(pt_engine, runs=args.runs, img_size=args.imgsz)
    ort_stats = benchmark_engine(ort_engine, runs=args.runs, img_size=args.imgsz)
    speedup = round(pt_stats["p50_ms"] / max(ort_stats["p50_ms"], 1e-3), 2)

    report = {
        "onnx_model": str(onnx_path),
        "pytorch": pt_stats,
        "onnxruntime": ort_stats,
        "p50_speedup_x": speedup,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
