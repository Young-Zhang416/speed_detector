"""Ultralytics YOLO vehicle detection with ByteTrack (or configured) tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from speed_detector.detector import COCO_ID_TO_NAME, COCO_VEHICLE_CLASS_IDS

logger = logging.getLogger(__name__)


@dataclass
class VehicleDetection:
    """One vehicle detection in a single frame."""

    bbox_xyxy: tuple[float, float, float, float]
    class_id: int
    class_name: str
    track_id: int | None
    conf: float


class YOLOVehicleTracker:
    """Load YOLO weights and run per-frame tracking; keep vehicle classes only."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str | None = None,
        tracker: str | Path = "bytetrack.yaml",
    ) -> None:
        self.model_path = str(model_path)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.tracker = str(tracker)
        logger.info("Loading YOLO model: %s", self.model_path)
        self._model = YOLO(self.model_path)

    def track_frame(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Run tracking on one BGR frame; return vehicle detections."""
        kwargs: dict[str, Any] = {
            "source": frame,
            "stream": False,
            "persist": True,
            "verbose": False,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "classes": list(COCO_VEHICLE_CLASS_IDS),
            "tracker": self.tracker,
        }
        if self.device:
            kwargs["device"] = self.device
        results = self._model.track(**kwargs)
        if not results:
            return []
        r0 = results[0]
        out: list[VehicleDetection] = []
        boxes = r0.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        ids_tensor = boxes.id
        if ids_tensor is not None:
            ids = ids_tensor.cpu().numpy().astype(int)
        else:
            ids = None

        for i in range(len(xyxy)):
            cid = int(cls[i])
            if cid not in COCO_ID_TO_NAME:
                continue
            tid: int | None
            if ids is not None:
                tid = int(ids[i])
            else:
                tid = None
            x1, y1, x2, y2 = (float(xyxy[i, j]) for j in range(4))
            out.append(
                VehicleDetection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    class_id=cid,
                    class_name=COCO_ID_TO_NAME[cid],
                    track_id=tid,
                    conf=float(confs[i]),
                )
            )
        return out
