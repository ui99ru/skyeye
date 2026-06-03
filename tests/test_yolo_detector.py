"""YOLO detector (optional yolo extra) — skipped if ultralytics absent."""

import numpy as np
import pytest

pytest.importorskip("ultralytics")

from skyeye.core.datatypes import Frame  # noqa: E402
from skyeye.core.interfaces import Detector  # noqa: E402
from skyeye.core.yolo_detector import YoloDetector  # noqa: E402


@pytest.fixture(scope="module")
def detector():
    return YoloDetector(conf=0.5)  # loads/downloads yolov8n.pt once


def test_implements_protocol(detector):
    assert isinstance(detector, Detector)


def test_none_image_returns_empty(detector):
    assert detector.detect(Frame(0.0, 320, 240, None)) == []


def test_detect_returns_detection_list(detector):
    out = detector.detect(Frame(0.0, 320, 240, np.zeros((240, 320, 3), np.uint8)))
    assert isinstance(out, list)  # blank frame -> typically empty, but a valid list
