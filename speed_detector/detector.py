"""COCO vehicle class ids and names (shared by detection / tracking)."""

from __future__ import annotations

# COCO vehicle-related class ids and names
COCO_VEHICLE_CLASS_IDS: tuple[int, ...] = (2, 3, 5, 7)
COCO_ID_TO_NAME: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
