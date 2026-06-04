"""YOLO detector wrapper (branch C, P2) — optional, used by ``eval_detector``.

Exposes the same ``detect(frame) -> [Detection]`` interface as ``MOG2Detector`` so
the evaluation harness compares them apples-to-apples. ``ultralytics`` is imported
lazily so the rest of the package has no hard dependency on it (and MOG2-only runs
need neither ultralytics nor a GPU).
"""

from __future__ import annotations

from skyeye.core.datatypes import Detection, Frame


class YoloDetector:
    """Ultralytics YOLO behind the core detector interface.

    ``weights`` is a trained ``.pt``; ``imgsz`` defaults high (1280) because drones
    are small; ``device`` ``None`` lets ultralytics pick the GPU if present.
    """

    def __init__(self, weights: str, *, conf: float = 0.25, imgsz: int = 1280,
                 device=None, class_name: str = "drone"):
        from ultralytics import YOLO  # lazy: optional dependency
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.class_name = class_name

    def detect(self, frame: Frame) -> list[Detection]:
        res = self.model.predict(frame.image, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        out: list[Detection] = []
        for b in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append(Detection(bbox=(x1, y1, x2 - x1, y2 - y1),
                                  confidence=float(b.conf[0]), class_name=self.class_name))
        return out
