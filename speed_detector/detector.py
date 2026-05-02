"""COCO 车辆类别定义（供检测与跟踪模块复用）。"""

from __future__ import annotations

# COCO 中车辆相关类别 ID 与名称
COCO_VEHICLE_CLASS_IDS: tuple[int, ...] = (2, 3, 5, 7)
COCO_ID_TO_NAME: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
