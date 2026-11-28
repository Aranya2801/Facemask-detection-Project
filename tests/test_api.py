"""API tests with a stub detector, so they run without TensorFlow or weights."""
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from facemask.pipeline import Detection  # noqa: E402


class StubDetector:
    min_confidence = 0.6

    def __call__(self, img):
        return [Detection([1, 2, 30, 30], "with_mask", 0.97, 0.9, {}),
                Detection([50, 2, 30, 30], "without_mask", 0.88, 0.8, {})]


@pytest.fixture
def client(tmp_path):
    server = importlib.import_module("server")
    from facemask.alerts import AlertLogger
    server.detector = StubDetector()
    server.alert_log = AlertLogger(tmp_path)
    return server.app.test_client()


def _jpeg():
    ok, buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))
    return buf.tobytes()


def test_detect_endpoint(client):
    from io import BytesIO
    r = client.post("/api/detect", data={"image": (BytesIO(_jpeg()), "x.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    j = r.get_json()
    assert j["stats"]["total"] == 2
    assert j["stats"]["compliance_rate"] == 50.0
    assert j["detections"][1]["label"] == "without_mask"


def test_detect_requires_image(client):
    assert client.post("/api/detect").status_code == 400


def test_stats_and_config(client):
    assert client.get("/api/stats").status_code == 200
    r = client.put("/api/config", json={"alerts_enabled": False, "min_confidence": 0.7})
    assert r.get_json() == {"alerts_enabled": False, "min_confidence": 0.7}


def test_alert_logger_cooldown(tmp_path):
    from facemask.alerts import AlertLogger
    log = AlertLogger(tmp_path, cooldown=60)
    d = [Detection([0, 0, 10, 10], "without_mask", 0.9, 0.9, {})]
    frame = np.zeros((20, 20, 3), np.uint8)
    assert log(frame, d) is True
    assert log(frame, d) is False      # inside cooldown
    assert len(log.recent()) == 1
