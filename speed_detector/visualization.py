"""Bounding boxes, calibration overlay, and text."""

from __future__ import annotations

import cv2
import numpy as np

from speed_detector.calibration import HomographyCalibrator


def draw_calibration_region(
    frame: np.ndarray,
    calibrator: HomographyCalibrator | None,
    color: tuple[int, int, int] = (0, 255, 255),
) -> None:
    """Draw calibration polygon on the frame."""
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
    """Draw bbox and label text."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
    if track_id is None:
        line = f"{class_name}"
    elif has_speed and speed_kmh is not None:
        line = f"ID {track_id} {class_name} {speed_kmh:.1f} km/h"
    elif has_speed:
        line = f"ID {track_id} {class_name} -- km/h"
    else:
        line = f"ID {track_id} {class_name} (no speed)"
    (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(y1 - 4, th + 4)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), (0, 0, 0), -1)
    cv2.putText(frame, line, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def draw_virtual_gates(
    frame: np.ndarray,
    line_1: tuple[tuple[float, float], tuple[float, float]],
    line_2: tuple[tuple[float, float], tuple[float, float]],
    *,
    color1: tuple[int, int, int] = (0, 165, 255),
    color2: tuple[int, int, int] = (255, 128, 0),
) -> None:
    """Draw both gate lines extended across the frame."""
    h, w = frame.shape[:2]

    def _extend(
        p0: tuple[float, float],
        p1: tuple[float, float],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        d = np.array([p1[0] - p0[0], p1[1] - p0[1]], dtype=np.float64)
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            i0 = (int(p0[0]), int(p0[1]))
            return i0, i0
        d /= n
        span = float(max(w, h) * 3)
        c = np.array([(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5], dtype=np.float64)
        q0 = tuple(np.round(c - d * span).astype(int).tolist())
        q1 = tuple(np.round(c + d * span).astype(int).tolist())
        return q0, q1  # type: ignore[return-value]

    a0, a1 = _extend(line_1[0], line_1[1])
    b0, b1 = _extend(line_2[0], line_2[1])
    cv2.line(frame, a0, a1, color1, 2, cv2.LINE_AA)
    cv2.line(frame, b0, b1, color2, 2, cv2.LINE_AA)


def draw_fallback_banner(frame: np.ndarray, text: str) -> None:
    """Draw a small banner at the top-left (status messages)."""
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
