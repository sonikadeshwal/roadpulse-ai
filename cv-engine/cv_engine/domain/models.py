"""Domain models and abstract interfaces for the RoadPulse CV Engine.

Demonstrates clean Object-Oriented Programming (OOP) with Abstract Base Classes,
type-safe dataclasses, and domain enums.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class SeverityLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class InferenceBackend(str, Enum):
    PYTORCH = "pytorch"
    ONNXRUNTIME = "onnxruntime"


DAMAGE_CLASSES: Dict[int, str] = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole",
    4: "Other Distress",
}


@dataclass(frozen=True)
class BoundingBox:
    """Immutable 2D bounding box in pixel coordinates [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def iou(self, other: BoundingBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
        }


@dataclass
class Detection:
    """Single road surface distress detection."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    severity: SeverityLevel = SeverityLevel.LOW
    priority_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox.to_dict(),
            "severity": self.severity.value,
            "priority_score": round(self.priority_score, 4),
        }


@dataclass
class InferenceMetrics:
    """Latency and runtime telemetry for a single inference pass."""

    backend: InferenceBackend
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    cache_hit: bool = False
    spatial_clusters: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend.value,
            "preprocess_ms": round(self.preprocess_ms, 2),
            "inference_ms": round(self.inference_ms, 2),
            "postprocess_ms": round(self.postprocess_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "fps": round(1000.0 / self.total_ms, 2) if self.total_ms > 0 else 0.0,
            "cache_hit": self.cache_hit,
            "spatial_clusters": self.spatial_clusters,
        }


@dataclass
class InferenceResult:
    """Full structured output returned by the CV inference engine."""

    image_width: int
    image_height: int
    detections: List[Detection] = field(default_factory=list)
    metrics: Optional[InferenceMetrics] = None
    top_priority_damage: Optional[Detection] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "detection_count": len(self.detections),
            "detections": [d.to_dict() for d in self.detections],
            "top_priority_damage": (
                self.top_priority_damage.to_dict() if self.top_priority_damage else None
            ),
            "metrics": self.metrics.to_dict() if self.metrics else None,
        }


@dataclass
class LiDARCluster:
    """Detected pothole cluster from 3D LiDAR point cloud."""

    cluster_id: int
    depth_mm: float
    area_cm2: float
    point_count: int
    centroid_x: float
    centroid_y: float
    severity: SeverityLevel

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pothole_id": self.cluster_id,
            "depth_mm": round(self.depth_mm, 1),
            "area_cm2": round(self.area_cm2, 1),
            "point_count": self.point_count,
            "centroid": {"x": round(self.centroid_x, 2), "y": round(self.centroid_y, 2)},
            "severity": self.severity.value,
        }


class BaseDetector(ABC):
    """Abstract base class for Computer Vision object detectors."""

    @abstractmethod
    def warmup(self, runs: int = 2) -> None:
        """Warm up the inference engine before serving traffic."""

    @abstractmethod
    def predict(self, image: np.ndarray, conf_threshold: float = 0.25) -> InferenceResult:
        """Run end-to-end detection on an RGB numpy image."""


class BaseSeverityEstimator(ABC):
    """Abstract base class for 3D depth / severity estimators."""

    @abstractmethod
    def estimate(self, points: np.ndarray) -> List[LiDARCluster]:
        """Estimate distress clusters and severity from a 3D point cloud (N x 3)."""
