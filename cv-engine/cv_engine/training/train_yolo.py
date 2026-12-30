"""Reproducible YOLOv8s Training & Validation Pipeline for Road Distress Detection."""

from __future__ import annotations

import argparse
from pathlib import Path


def train_yolo(
    data_yaml: Path,
    base_model: str = "yolov8s.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
    project_dir: Path = Path("runs/detect"),
    run_name: str = "road_distress_v2",
) -> None:
    from ultralytics import YOLO

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(project_dir),
        name=run_name,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.1,
        patience=10,
        cos_lr=True,
    )
    metrics = model.val(data=str(data_yaml), imgsz=imgsz)
    print(f"Training complete. mAP50={metrics.box.map50:.4f}, mAP50-95={metrics.box.map:.4f}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8s on RDD2022 road damage dataset")
    parser.add_argument("--data", type=Path, required=True, help="Path to dataset data.yaml")
    parser.add_argument("--model", type=str, default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    train_yolo(args.data, args.model, args.epochs, args.imgsz, args.batch)


if __name__ == "__main__":
    main()
