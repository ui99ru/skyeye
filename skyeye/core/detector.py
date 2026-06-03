"""Background-subtraction detector (change-order v2, C3).

``MOG2Detector`` satisfies the ``Detector`` Protocol. It is the core detector
for tripod / static-camera footage (branch B swifts, and any fixed-mount branch-A
use): an MOG2 background model flags moving pixels, which are grouped into
bounding boxes. No learned model, no GPU — robust against a near-static sky.

It reads ``frame.image`` (the captured ndarray); in pure simulation, where the
sensor reports geometry only and ``image is None``, it returns no detections
(the sim path uses ``SimSensor``'s own detector instead). YOLO can later be
added as an alternative ``Detector`` for branch A without changing the seam.
"""

from __future__ import annotations

import cv2
import numpy as np

from skyeye.core.datatypes import Detection, Frame


class MOG2Detector:
    """Moving-object detector via MOG2 background subtraction + contours."""

    def __init__(
        self,
        *,
        history: int = 200,
        var_threshold: float = 16.0,
        detect_shadows: bool = False,
        min_area: float = 4.0,
        learning_rate: float = -1.0,
        open_ksize: int = 3,
        max_detections: int | None = None,
    ):
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows
        )
        self.min_area = float(min_area)
        self.learning_rate = float(learning_rate)
        self._kernel = np.ones((open_ksize, open_ksize), np.uint8)
        # frames yielding more than this many detections are treated as a global
        # disturbance (exposure/focus shift, camera shake) and dropped — keeps a
        # noise burst from spawning thousands of spurious tracks. None = no cap.
        self.max_detections = max_detections

    def detect(self, frame: Frame) -> list[Detection]:
        img = frame.image
        if img is None:
            return []

        mask = self._bg.apply(img, learningRate=self.learning_rate)
        # drop shadow/uncertain pixels (MOG2 marks shadows as 127), keep solid fg
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            # confidence: how solidly the box is filled with foreground (0..1)
            confidence = float(min(1.0, area / max(w * h, 1)))
            detections.append(
                Detection(bbox=(float(x), float(y), float(w), float(h)),
                          confidence=confidence, class_name=None)
            )
        if self.max_detections is not None and len(detections) > self.max_detections:
            return []  # disturbed frame — drop it rather than flood the tracker
        return detections
