"""检测框、标定区域与文字叠加。"""

from __future__ import annotations

import cv2
import numpy as np

from speed_detector.calibration import HomographyCalibrator


def draw_calibration_region(
    frame: np.ndarray,
    calibrator: HomographyCalibrator | None,
    color: tuple[int, int, int] = (0, 255, 255),
) -> None:
    """在帧上绘制标定四边形（或多边形）。"""
    if calibrator is None or not calibrator.is_valid:
        return
    poly = calibrator.image_points_polygon
    if poly is None or len(poly) < 2:
        return
    pts = poly.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)


def draw_vehicle_annotation(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    class_name: str,
    track_id: int | None,
    speed_kmh: float | None,
    *,
    has_speed: bool,
) -> None:
    """绘制 bbox 与标签。"""
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
    if track_id is None:
        line = f"{class_name}"
    elif has_speed and speed_kmh is not None:
        line = f"ID {track_id} {class_name} {speed_kmh:.1f} km/h"
    elif has_speed:
        line = f"ID {track_id} {class_name} -- km/h"
    else:
        line = f"ID {track_id} {class_name} (无标定)"
    (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(y1 - 4, th + 4)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), (0, 0, 0), -1)
    cv2.putText(frame, line, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def draw_fallback_banner(frame: np.ndarray, text: str) -> None:
    """在左上角绘制提示条（无标定等）。"""
    cv2.rectangle(frame, (0, 0), (min(800, frame.shape[1]), 36), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 200, 255),
        2,
    )
