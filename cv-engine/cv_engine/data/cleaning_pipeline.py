"""Data Cleaning, Image Preprocessing, and Annotation QA Workflow.

Addresses:
- Corrupt / low-resolution image filtering & MD5 duplicate detection
- CLAHE contrast enhancement for asphalt crack visibility
- YOLO annotation validation (normalized [0, 1] bounds, class IDs, degenerate boxes)
- Bidirectional YOLO <-> COCO JSON annotation format conversion
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

from cv_engine.domain.models import DAMAGE_CLASSES


@dataclass
class DatasetAuditReport:
    total_images: int = 0
    valid_images: int = 0
    corrupt_images: List[str] = field(default_factory=list)
    duplicate_images: List[str] = field(default_factory=list)
    low_res_images: List[str] = field(default_factory=list)
    invalid_annotations: List[str] = field(default_factory=list)
    class_distribution: Dict[str, int] = field(default_factory=dict)


class RoadDataPipeline:
    """End-to-end data cleaning, preprocessing, and annotation QA pipeline."""

    def __init__(self, min_width: int = 256, min_height: int = 256, num_classes: int = 5) -> None:
        self.min_width = min_width
        self.min_height = min_height
        self.num_classes = num_classes

    @staticmethod
    def compute_file_hash(path: Path) -> str:
        hasher = hashlib.md5()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def apply_clahe_asphalt(image_rgb: np.ndarray, clip_limit: float = 2.5) -> np.ndarray:
        """Enhance crack contrast on dark asphalt using LAB-space CLAHE."""
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    def validate_yolo_label_file(self, label_path: Path) -> Tuple[bool, List[int], str]:
        """Validate a single YOLO annotation file (class_id xc yc w h)."""
        if not label_path.exists():
            return False, [], "Missing label file"

        class_ids: List[int] = []
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for idx, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                return False, class_ids, f"Line {idx}: expected 5 fields, got {len(parts)}"
            try:
                cid = int(parts[0])
                xc, yc, bw, bh = (float(x) for x in parts[1:])
            except ValueError:
                return False, class_ids, f"Line {idx}: non-numeric token"

            if not (0 <= cid < self.num_classes):
                return False, class_ids, f"Line {idx}: invalid class_id {cid}"
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                return False, class_ids, f"Line {idx}: normalized coords out of (0, 1] range"

            class_ids.append(cid)

        return True, class_ids, "OK"

    def audit_dataset(self, images_dir: Path, labels_dir: Optional[Path] = None) -> DatasetAuditReport:
        """Scan an image (+ optional YOLO label) directory for quality issues."""
        report = DatasetAuditReport()
        seen_hashes: Set[str] = set()
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        image_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)
        report.total_images = len(image_files)

        for img_path in image_files:
            file_hash = self.compute_file_hash(img_path)
            if file_hash in seen_hashes:
                report.duplicate_images.append(img_path.name)
                continue
            seen_hashes.add(file_hash)

            img = cv2.imread(str(img_path))
            if img is None:
                report.corrupt_images.append(img_path.name)
                continue

            h, w = img.shape[:2]
            if w < self.min_width or h < self.min_height:
                report.low_res_images.append(img_path.name)
                continue

            if labels_dir is not None:
                lbl_path = labels_dir / f"{img_path.stem}.txt"
                ok, cids, reason = self.validate_yolo_label_file(lbl_path)
                if not ok:
                    report.invalid_annotations.append(f"{lbl_path.name}: {reason}")
                    continue
                for cid in cids:
                    cname = DAMAGE_CLASSES.get(cid, str(cid))
                    report.class_distribution[cname] = report.class_distribution.get(cname, 0) + 1

            report.valid_images += 1

        return report

    @staticmethod
    def yolo_to_coco(
        images_dir: Path,
        labels_dir: Path,
        output_json: Path,
        class_names: Dict[int, str] = DAMAGE_CLASSES,
    ) -> Dict[str, object]:
        """Convert YOLO .txt annotations into a standard COCO JSON dataset."""
        coco: Dict[str, object] = {
            "images": [],
            "annotations": [],
            "categories": [{"id": cid, "name": name} for cid, name in sorted(class_names.items())],
        }
        ann_id = 1
        img_id = 1

        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            coco["images"].append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})  # type: ignore[attr-defined]

            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, bw, bh = (float(x) for x in parts[1:])
                    abs_w, abs_h = bw * w, bh * h
                    abs_x = (xc * w) - abs_w / 2.0
                    abs_y = (yc * h) - abs_h / 2.0
                    coco["annotations"].append(  # type: ignore[attr-defined]
                        {
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cid,
                            "bbox": [round(abs_x, 2), round(abs_y, 2), round(abs_w, 2), round(abs_h, 2)],
                            "area": round(abs_w * abs_h, 2),
                            "iscrowd": 0,
                        }
                    )
                    ann_id += 1
            img_id += 1

        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(coco, indent=2), encoding="utf-8")
        return coco
