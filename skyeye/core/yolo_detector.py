"""YOLO object detector (change-order v2 — optional `yolo` extra).

``YoloDetector`` satisfies the ``Detector`` Protocol via Ultralytics YOLOv8. An
alternative to ``MOG2Detector`` for branch A (larger targets, real classes:
COCO has ``bird`` = 14, ``airplane`` = 4) and for moving-camera footage where
background subtraction fails. For tiny distant swift silhouettes it tends to
miss (small/below-distribution), where MOG2's motion cue wins — the two are
swappable behind the same interface, pick per scenario.

Ultralytics/torch are heavy and optional; imported lazily so the package loads
without them. Install via ``pip install -e ".[yolo]"``.
"""

from __future__ import annotations

from skyeye.core.datatypes import Detection, Frame


class YoloDetector:
    """Ultralytics YOLOv8 detector. ``classes`` restricts to COCO ids (e.g. [14]
    for birds); ``None`` keeps all."""

    def __init__(
        self,
        model: str = "yolov8n.pt",
        *,
        conf: float = 0.25,
        classes: list[int] | None = None,
        imgsz: int = 640,
        device: str = "cpu",
    ):
        from ultralytics import YOLO

        self._model = YOLO(model)
        self.conf = float(conf)
        self.classes = classes
        self.imgsz = int(imgsz)
        self.device = device
        self.names = self._model.names

    def detect(self, frame: Frame) -> list[Detection]:
        if frame.image is None:
            return []
        result = self._model.predict(
            frame.image, conf=self.conf, imgsz=self.imgsz,
            classes=self.classes, device=self.device, verbose=False,
        )[0]
        detections: list[Detection] = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            cls = int(box.cls[0])
            detections.append(Detection(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                confidence=float(box.conf[0]),
                class_name=self.names.get(cls, str(cls)),
            ))
        return detections
