# RoadPulse AI — Distributed Computer Vision & LiDAR Distress Platform

An end-to-end, microservices-based **Computer Vision and 3D LiDAR Road Inspection Platform** combining **YOLOv8s**, **ONNX Runtime**, **ResNet-18**, and **RANSAC + DBSCAN** point-cloud analysis, orchestrated via **NestJS**, **Apache Kafka**, **Docker**, and a **React + TypeScript** telemetry dashboard.

**Live Demo (Vercel):** https://roadpulse-ai-fawn.vercel.app/

---

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript UI (Nginx)"] -->|REST / Multipart| GW["NestJS API Gateway (:3000)"]
    GW -->|Produce: road.frames.raw| KF["Apache Kafka (KRaft :9092)"]
    KF -->|Consume| WK["Python CV Worker (YOLOv8 / ONNX + ResNet)"]
    WK -->|Produce: road.detections.completed| KF
    KF -->|Consume Results| GW
    GW -->|HTTP Bridge / LiDAR Sim| CV["FastAPI CV Engine (:8000)"]
```

---

## Engineering Highlights

### 1. Computer Vision & Inference Optimization (`cv-engine/`)
- **OOP Architecture (`cv_engine/domain/models.py`)**: Abstract Base Classes (`BaseDetector`, `BaseSeverityEstimator`), immutable `BoundingBox`, `Detection`, `InferenceMetrics`, and `LiDARCluster` dataclasses.
- **Dual-Backend Inference (`cv_engine/inference/yolo_engine.py`)**: Supports **PyTorch (YOLOv8s)** (`best.pt`) and **ONNX Runtime** (`best.onnx` with `ORT_ENABLE_ALL` graph optimization), warmup passes, and per-frame latency telemetry (`preprocess_ms`, `inference_ms`, `postprocess_ms`, `FPS`).
- **ResNet-18 Patch Classifier (`cv_engine/inference/resnet_classifier.py`)**: Transfer-learning surface condition classifier (`Intact Asphalt`, `Minor Surface Wear`, `Moderate Cracking`, `Severe Structural Distress`) with ONNX export.
- **3D LiDAR Depth & Severity (`cv_engine/inference/lidar_analyzer.py`)**: **RANSAC** ground-plane segmentation + **DBSCAN** spatial clustering to measure pothole depth (mm), surface area (cm²), and severity (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- **Model Export & Benchmarking (`cv_engine/inference/optimizer.py`)**: CLI to export `best.pt` → `best.onnx` and benchmark `p50`/`p95` latency and FPS.

### 2. Python Data Structures & Algorithms (`cv_engine/dsa/spatial_and_cache.py`)
- **`LRUCache`**: $O(1)$ `get`/`put` implemented from scratch using a Doubly Linked List + Hash Map for frame-hash inference caching.
- **`SeverityMaxHeap`**: Binary Max-Heap for $O(\log N)$ priority ranking and top-$K$ critical distress extraction.
- **`SpatialQuadTree`**: 2D QuadTree for spatial indexing and regional hotspot queries across detected bounding boxes.
- **`custom_nms`**: Vectorized IoU-based Non-Maximum Suppression implemented from scratch in NumPy.

### 3. Data Cleaning, Preprocessing & Training (`cv_engine/data/`, `cv_engine/training/`)
- **Data QA Pipeline (`cleaning_pipeline.py`)**: MD5 duplicate image detection, corrupt/low-resolution filtering, LAB-space **CLAHE** asphalt crack contrast enhancement, YOLO `.txt` annotation validation, and **YOLO → COCO JSON** format conversion.
- **Training Scripts**: Reproducible `train_yolo.py` (YOLOv8s on RDD2022) and `train_resnet.py` (PyTorch ResNet-18 with `AdamW`, `CosineAnnealingLR`, and ONNX export).

### 4. NestJS Microservices & Apache Kafka (`api-gateway/`)
- Modular **NestJS** (`TypeScript`) service with `KafkaModule`, `InferenceModule`, and `HealthModule`.
- Publishes frame-analysis jobs to `road.frames.raw` via **KafkaJS** and asynchronously consumes results from `road.detections.completed` (with automatic HTTP direct-bridge fallback when running standalone).

### 5. React + TypeScript Dashboard (`frontend/`)
- Interactive HTML5 `<canvas>` bounding-box & severity overlay, confidence & CLAHE controls, ResNet surface condition readout, LiDAR RANSAC/DBSCAN simulator, and Kafka job monitor.

---

## Model Training Results (RDD2022 & Pothole Dataset)

| Experiment | Training Images | Epochs | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| A: Pothole Only (1 class) | 994 | 30 | 0.659 | 0.592 | 0.642 | 0.320 |
| B: RDD2022 Subset (5 classes) | 3,000 | 15 | 0.480 | 0.412 | 0.384 | 0.184 |

---

## Quickstart (Docker & Linux)

### Run Full Distributed Stack (Kafka + Python CV + NestJS + React)
```bash
docker compose up --build -d
```
- **React Dashboard:** `http://localhost:5173`
- **NestJS API Gateway:** `http://localhost:3000/api/v1/health`
- **FastAPI CV Engine:** `http://localhost:8000/health`

### Run Local Tests
```bash
make test-all
```
- **Python (`pytest`):** `cv-engine/.venv/bin/pytest cv-engine/tests -v`
- **NestJS (`jest` + `tsc`):** `cd api-gateway && npm test && npm run build`
- **React (`tsc` + `vite`):** `cd frontend && npm run build`

---

## Authors
Sonika Deshwal & Ayush Dobriyal — B.Tech CSE (AI & ML), Lovely Professional University.
