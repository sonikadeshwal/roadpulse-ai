import io
from PIL import Image
from fastapi.testclient import TestClient

from cv_engine.api.server import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "cv-engine"


def test_lidar_sim_endpoint():
    resp = client.post("/v1/lidar-sim", json={"pothole1_depth_mm": 70, "pothole2_depth_mm": 28})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["clusters"]) == 2


def test_detect_endpoint_accepts_image():
    buf = io.BytesIO()
    Image.new("RGB", (320, 320), color=(90, 90, 90)).save(buf, format="PNG")
    buf.seek(0)
    resp = client.post(
        "/v1/detect",
        files={"file": ("road.png", buf, "image/png")},
        data={"conf": "0.25", "enhance_clahe": "true"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["image_width"] == 320
    assert data["image_height"] == 320
    assert "surface_condition" in data
    assert "metrics" in data
