"""3D LiDAR Point Cloud Road Plane & Pothole Severity Analyzer.

Uses RANSAC for ground-plane segmentation and DBSCAN for spatial clustering
of road depressions, computing depth (mm), surface area (cm²), and severity.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from sklearn.cluster import DBSCAN

from cv_engine.domain.models import BaseSeverityEstimator, LiDARCluster, SeverityLevel


class LiDARAnalyzer(BaseSeverityEstimator):
    """RANSAC + DBSCAN 3D point cloud analyzer for road distress depth estimation."""

    def __init__(
        self,
        ransac_threshold_m: float = 0.01,
        ransac_iters: int = 300,
        damage_distance_m: float = 0.015,
        dbscan_eps: float = 0.08,
        dbscan_min_samples: int = 8,
        road_width_m: float = 4.0,
        road_length_m: float = 10.0,
        seed: int = 0,
    ) -> None:
        self.ransac_threshold_m = ransac_threshold_m
        self.ransac_iters = ransac_iters
        self.damage_distance_m = damage_distance_m
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.road_width_m = road_width_m
        self.road_length_m = road_length_m
        self.seed = seed

    @staticmethod
    def classify_severity(depth_mm: float) -> SeverityLevel:
        if depth_mm < 25.0:
            return SeverityLevel.LOW
        if depth_mm <= 50.0:
            return SeverityLevel.MEDIUM
        if depth_mm <= 80.0:
            return SeverityLevel.HIGH
        return SeverityLevel.CRITICAL

    def fit_road_plane_ransac(self, points: np.ndarray) -> Tuple[np.ndarray, float]:
        """Fit dominant road plane ax + by + cz + d = 0 using RANSAC."""
        if len(points) < 3:
            raise ValueError("Need at least 3 3D points to fit a plane")

        rng = np.random.default_rng(self.seed)
        best_count = -1
        best_plane: Tuple[np.ndarray, float] = (np.array([0.0, 0.0, 1.0]), 0.0)

        for _ in range(self.ransac_iters):
            idx = rng.choice(len(points), 3, replace=False)
            a, b, c = points[idx[0]], points[idx[1]], points[idx[2]]
            normal = np.cross(b - a, c - a)
            norm = float(np.linalg.norm(normal))
            if norm < 1e-9:
                continue
            normal = normal / norm
            offset = float(-normal @ a)
            inliers = int((np.abs(points @ normal + offset) < self.ransac_threshold_m).sum())
            if inliers > best_count:
                best_count = inliers
                best_plane = (normal, offset)

        return best_plane

    def estimate(self, points: np.ndarray) -> List[LiDARCluster]:
        """Segment road plane and cluster anomalous depressions into potholes."""
        normal, offset = self.fit_road_plane_ransac(points)
        distances = np.abs(points @ normal + offset)
        damage_mask = distances > self.damage_distance_m

        if not np.any(damage_mask):
            return []

        damaged_pts = points[damage_mask]
        damaged_dists = distances[damage_mask]
        labels = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.dbscan_min_samples,
        ).fit_predict(damaged_pts[:, :2])

        area_per_point = (self.road_length_m * self.road_width_m) / max(len(points), 1)
        clusters: List[LiDARCluster] = []

        for label in sorted(set(labels) - {-1}):
            cluster_mask = labels == label
            depth_mm = float(damaged_dists[cluster_mask].max() * 1000.0)
            area_cm2 = float(cluster_mask.sum() * area_per_point * 10000.0)
            cx = float(damaged_pts[cluster_mask, 0].mean())
            cy = float(damaged_pts[cluster_mask, 1].mean())
            clusters.append(
                LiDARCluster(
                    cluster_id=int(label) + 1,
                    depth_mm=depth_mm,
                    area_cm2=area_cm2,
                    point_count=int(cluster_mask.sum()),
                    centroid_x=cx,
                    centroid_y=cy,
                    severity=self.classify_severity(depth_mm),
                )
            )

        return clusters

    def simulate_road_scan(
        self,
        pothole1_depth_mm: float = 60.0,
        pothole2_depth_mm: float = 30.0,
        num_points: int = 60000,
    ) -> Dict[str, object]:
        """Generate a synthetic 10m x 4m LiDAR road scan and analyze it."""
        rng = np.random.default_rng(self.seed)
        x = rng.uniform(0.0, self.road_length_m, num_points)
        y = rng.uniform(0.0, self.road_width_m, num_points)
        z = rng.normal(0.0, 0.002, num_points)

        potholes = [
            (3.0, 1.5, 0.25, pothole1_depth_mm / 1000.0),
            (7.0, 2.8, 0.18, pothole2_depth_mm / 1000.0),
        ]
        for cx, cy, r, depth_m in potholes:
            z[(x - cx) ** 2 + (y - cy) ** 2 < r**2] -= depth_m

        points = np.c_[x, y, z]
        clusters = self.estimate(points)

        # Downsample scatter preview for lightweight JSON transport
        step = max(1, num_points // 1200)
        normal, offset = self.fit_road_plane_ransac(points)
        dists = np.abs(points @ normal + offset)
        preview = [
            {
                "x": round(float(points[i, 0]), 2),
                "y": round(float(points[i, 1]), 2),
                "depth_mm": round(float(dists[i] * 1000.0), 1),
            }
            for i in range(0, num_points, step)
        ]

        return {
            "total_points": num_points,
            "clusters": [c.to_dict() for c in clusters],
            "point_cloud_preview": preview,
        }
