import numpy as np
from cv_engine.domain.models import InferenceBackend, SeverityLevel
from cv_engine.inference.lidar_analyzer import LiDARAnalyzer
from cv_engine.inference.resnet_classifier import ResNetDistressClassifier
from cv_engine.inference.yolo_engine import YOLOInferenceEngine


def test_lidar_ransac_dbscan_simulation():
    analyzer = LiDARAnalyzer()
    result = analyzer.simulate_road_scan(pothole1_depth_mm=65.0, pothole2_depth_mm=30.0, num_points=25000)
    clusters = result["clusters"]
    assert len(clusters) == 2
    severities = {c["severity"] for c in clusters}
    assert SeverityLevel.HIGH.value in severities
    assert SeverityLevel.MEDIUM.value in severities


def test_yolo_engine_cache_hit_and_metrics():
    engine = YOLOInferenceEngine(weights_path=None, backend=InferenceBackend.PYTORCH)
    img = np.zeros((320, 320, 3), dtype=np.uint8)

    r1 = engine.predict(img, conf_threshold=0.25, use_cache=True)
    assert r1.metrics is not None
    assert r1.metrics.cache_hit is False

    r2 = engine.predict(img, conf_threshold=0.25, use_cache=True)
    assert r2.metrics is not None
    assert r2.metrics.cache_hit is True


def test_resnet_classifier_fallback():
    clf = ResNetDistressClassifier()
    smooth = np.full((128, 128, 3), 100, dtype=np.uint8)
    label, conf = clf.classify(smooth)
    assert label == "Intact Asphalt"
    assert 0.0 < conf <= 1.0
