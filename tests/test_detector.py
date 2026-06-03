"""MOG2 background-subtraction detector (change-order v2, C3).

Synthetic frames: learn a black background, then introduce white squares and
check they are detected as foreground boxes at the right places.
"""

import cv2
import numpy as np

from skyeye.core.datatypes import Frame
from skyeye.core.detector import MOG2Detector
from skyeye.core.interfaces import Detector

H, W = 240, 320


def _frame(img, t_ms=0.0):
    return Frame(timestamp_ms=t_ms, width=W, height=H, image=img)


def _blank():
    return np.zeros((H, W, 3), np.uint8)


def _with_squares(centres, s=20):
    img = _blank()
    for cx, cy in centres:
        cv2.rectangle(img, (cx - s // 2, cy - s // 2), (cx + s // 2, cy + s // 2),
                      (255, 255, 255), -1)
    return img


def _warm(det, n=40):
    for _ in range(n):
        det.detect(_frame(_blank()))


def test_implements_protocol():
    assert isinstance(MOG2Detector(), Detector)


def test_none_image_no_detection():
    det = MOG2Detector()
    assert det.detect(_frame(None)) == []


def test_static_background_no_detection():
    det = MOG2Detector(min_area=20)
    _warm(det)
    assert det.detect(_frame(_blank())) == []


def test_detects_single_object():
    det = MOG2Detector(min_area=20)
    _warm(det)
    dets = det.detect(_frame(_with_squares([(110, 90)])))
    assert len(dets) == 1
    cx = dets[0].bbox[0] + dets[0].bbox[2] / 2
    cy = dets[0].bbox[1] + dets[0].bbox[3] / 2
    assert abs(cx - 110) < 4 and abs(cy - 90) < 4


def test_detects_multiple_objects():
    det = MOG2Detector(min_area=20)
    _warm(det)
    dets = det.detect(_frame(_with_squares([(60, 60), (250, 180)])))
    assert len(dets) == 2


def test_min_area_filters_specks():
    det = MOG2Detector(min_area=500)  # 20x20 square (~400 px) is below threshold
    _warm(det)
    dets = det.detect(_frame(_with_squares([(110, 90)], s=20)))
    assert dets == []


def test_max_detections_drops_disturbed_frame():
    det = MOG2Detector(min_area=20, max_detections=3)
    _warm(det)
    centres = [(40 * i + 30, 60) for i in range(6)]   # 6 objects > cap of 3
    assert det.detect(_frame(_with_squares(centres))) == []
