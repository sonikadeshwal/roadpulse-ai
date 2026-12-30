"""Optimized Computer Vision Inference Engine supporting PyTorch (YOLOv8) & ONNX Runtime.

Integrates:
- OOP BaseDetector interface
- O(1) LRUCache for frame hash deduplication
- Binary Max-Heap (SeverityMaxHeap) for top-priority distress ranking
- 2D SpatialQuadTree for hotspot indexing
- Custom vectorized NMS (custom_nms) for ONNX Runtime post-processing
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from cv_engine.domain.models import (
    DAMAGE_CLASSES,
    BaseDetector,
    BoundingBox,
    Detection,
    InferenceBackend,
    InferenceMetrics,
    InferenceResult,
    SeverityLevel,
)
from cv_engine.dsa.spatial_and_cache import (
    LRUCache,
    Rect,
    SeverityMaxHeap,
    SpatialQuadTree,
    custom_nms,
)


class YOLOInferenceEngine(BaseDetector):
    """Production-ready YOLOv8 inference engine with ONNX Runtime & DSA optimizations."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        onnx_path: Optional[Path] = None,
        backend: InferenceBackend = InferenceBackend.PYTORCH,
        img_size: int = 640,
        iou_threshold: float = 0.45,
        cache_capacity: int = 128,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self.backend = backend
        self.img_size = img_size
        self.iou_threshold = iou_threshold
        self.class_names = class_names or DAMAGE_CLASSES
        self._cache: LRUCache[str, InferenceResult] = LRUCache(capacity=cache_capacity)
        self._yolo_model = None
        self._ort_session = None

        self._load_backend()

    def _load_backend(self) -> None:
        if self.backend == InferenceBackend.ONNXRUNTIME and self.onnx_path and self.onnx_path.exists():
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self.onnx_path), sess_options=sess_opts, providers=providers
            )
            return

        if self.weights_path and self.weights_path.exists():
            try:
                from ultralytics import YOLO

                self._yolo_model = YOLO(str(self.weights_path))
                if hasattr(self._yolo_model, "names") and self._yolo_model.names:
                    self.class_names = {int(k): str(v) for k, v in self._yolo_model.names.items()}
                self.backend = InferenceBackend.PYTORCH
            except ImportError:
                self._yolo_model = None

    @property
    def is_loaded(self) -> bool:
        return self._yolo_model is not None or self._ort_session is not None

    def warmup(self, runs: int = 2) -> None:
        dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        for _ in range(runs):
            self._run_raw_inference(dummy, conf_threshold=0.5)

    @staticmethod
    def _frame_hash(image: np.ndarray, conf_threshold: float) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(image.tobytes())
        h.update(f"{conf_threshold:.3f}".encode("utf-8"))
        return h.hexdigest()

    @staticmethod
    def _letterbox(image: np.ndarray, new_shape: int = 640) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = image.shape[:2]
        scale = min(new_shape / h, new_shape / w)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = (new_shape - nw) // 2, (new_shape - nh) // 2
        canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
        return canvas, scale, (pad_w, pad_h)

    @staticmethod
    def _score_severity(class_id: int, confidence: float, box_area: float, img_area: float) -> Tuple[SeverityLevel, float]:
        area_ratio = box_area / max(img_area, 1.0)
        class_weight = {3: 1.5, 2: 1.35, 1: 1.1, 0: 1.0, 4: 0.9}.get(class_id, 1.0)
        priority = min(1.0, (0.55 * confidence + 0.45 * min(1.0, area_ratio * 12.0)) * class_weight)

        if priority >= 0.78:
            return SeverityLevel.CRITICAL, priority
        if priority >= 0.58:
            return SeverityLevel.HIGH, priority
        if priority >= 0.35:
            return SeverityLevel.MEDIUM, priority
        return SeverityLevel.LOW, priority

    def _run_raw_inference(self, image: np.ndarray, conf_threshold: float) -> List[Detection]:
        h, w = image.shape[:2]
        img_area = float(h * w)
        detections: List[Detection] = []

        if self._ort_session is not None:
            canvas, scale, (pad_w, pad_h) = self._letterbox(image, self.img_size)
            blob = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
            blob = np.expand_dims(blob, axis=0)
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: blob})[0]
            # YOLOv8 ONNX output shape: (1, 4 + num_classes, num_anchors)
            preds = np.squeeze(outputs, axis=0).T
            boxes_xywh = preds[:, :4]
            class_scores = preds[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            confidences = class_scores[np.arange(len(class_scores)), class_ids]

            mask = confidences >= conf_threshold
            boxes_xywh = boxes_xywh[mask]
            confidences = confidences[mask]
            class_ids = class_ids[mask]

            if len(boxes_xywh) > 0:
                xyxy = np.empty_like(boxes_xywh)
                xyxy[:, 0] = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2 - pad_w) / scale
                xyxy[:, 1] = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2 - pad_h) / scale
                xyxy[:, 2] = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2 - pad_w) / scale
                xyxy[:, 3] = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2 - pad_h) / scale
                xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w)
                xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h)

                keep = custom_nms(xyxy, confidences, self.iou_threshold)
                for idx in keep:
                    cid = int(class_ids[idx])
                    conf = float(confidences[idx])
                    bbox = BoundingBox(*[float(v) for v in xyxy[idx]])
                    sev, prio = self._score_severity(cid, conf, bbox.area, img_area)
                    detections.append(
                        Detection(
                            class_id=cid,
                            class_name=self.class_names.get(cid, f"Class {cid}"),
                            confidence=conf,
                            bbox=bbox,
                            severity=sev,
                            priority_score=prio,
                        )
                    )
            return detections

        if self._yolo_model is not None:
            results = self._yolo_model.predict(image, conf=conf_threshold, imgsz=self.img_size, verbose=False)
            if results and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                for xyxy, c, conf in zip(xyxy_arr, cls_arr, conf_arr):
                    cid = int(c)
                    bbox = BoundingBox(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                    sev, prio = self._score_severity(cid, float(conf), bbox.area, img_area)
                    detections.append(
                        Detection(
                            class_id=cid,
                            class_name=self.class_names.get(cid, f"Class {cid}"),
                            confidence=float(conf),
                            bbox=bbox,
                            severity=sev,
                            priority_score=prio,
                        )
                    )
            return detections

        return detections

    def predict(self, image: np.ndarray, conf_threshold: float = 0.25, use_cache: bool = True) -> InferenceResult:
        t0 = time.perf_counter()
        h, w = image.shape[:2]

        cache_key = self._frame_hash(image, conf_threshold) if use_cache else ""
        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return InferenceResult(
                    image_width=cached.image_width,
                    image_height=cached.image_height,
                    detections=cached.detections,
                    top_priority_damage=cached.top_priority_damage,
                    metrics=InferenceMetrics(
                        backend=self.backend,
                        preprocess_ms=0.0,
                        inference_ms=0.0,
                        postprocess_ms=elapsed_ms,
                        total_ms=elapsed_ms,
                        cache_hit=True,
                        spatial_clusters=cached.metrics.spatial_clusters if cached.metrics else 0,
                    ),
                )

        t_pre = time.perf_counter()
        rgb = np.ascontiguousarray(image)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

        t_inf = time.perf_counter()
        detections = self._run_raw_inference(rgb, conf_threshold=conf_threshold)
        inference_ms = (time.perf_counter() - t_inf) * 1000.0

        t_post = time.perf_counter()
        heap = SeverityMaxHeap()
        qtree = SpatialQuadTree(Rect(0.0, 0.0, float(w), float(h)))
        for det in detections:
            heap.push(det)
            qtree.insert(det)

        top_damage = heap.peek()
        clusters = qtree.count_populated_leaves()
        postprocess_ms = (time.perf_counter() - t_post) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        result = InferenceResult(
            image_width=w,
            image_height=h,
            detections=detections,
            top_priority_damage=top_damage,
            metrics=InferenceMetrics(
                backend=self.backend,
                preprocess_ms=preprocess_ms,
                inference_ms=inference_ms,
                postprocess_ms=postprocess_ms,
                total_ms=total_ms,
                cache_hit=False,
                spatial_clusters=clusters,
            ),
        )

        if use_cache:
            self._cache.put(cache_key, result)

        return result
