import json
from pathlib import Path
import cv2
import numpy as np

from cv_engine.data.cleaning_pipeline import RoadDataPipeline


def test_clahe_preserves_shape_and_dtype():
    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    enhanced = RoadDataPipeline.apply_clahe_asphalt(img)
    assert enhanced.shape == img.shape
    assert enhanced.dtype == np.uint8


def test_dataset_audit_and_yolo_to_coco(tmp_path: Path):
    imgs = tmp_path / "images"
    lbls = tmp_path / "labels"
    imgs.mkdir()
    lbls.mkdir()

    # Valid image + valid label
    valid_img = np.full((320, 320, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(imgs / "road1.png"), valid_img)
    (lbls / "road1.txt").write_text("3 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Duplicate image
    cv2.imwrite(str(imgs / "road1_dup.png"), valid_img)

    # Low-res image
    small_img = np.full((64, 64, 3), 80, dtype=np.uint8)
    cv2.imwrite(str(imgs / "small.png"), small_img)

    pipeline = RoadDataPipeline(min_width=256, min_height=256)
    report = pipeline.audit_dataset(imgs, lbls)
    assert report.total_images == 3
    assert report.valid_images == 1
    assert len(report.duplicate_images) == 1
    assert len(report.low_res_images) == 1
    assert report.class_distribution["Pothole"] == 1

    coco_out = tmp_path / "coco.json"
    coco = RoadDataPipeline.yolo_to_coco(imgs, lbls, coco_out)
    assert coco_out.exists()
    parsed = json.loads(coco_out.read_text(encoding="utf-8"))
    assert len(parsed["annotations"]) >= 1
    assert len(coco["categories"]) == 5
