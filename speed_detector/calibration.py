"""Homography calibration: image plane to road plane (meters).

Oblique / non-overhead cameras
-------------------------------
Homography models projection between the **road plane** and the image. If the road is
approximately planar and `image_points` / `world_points_meters` are true correspondences on
that plane, a **bird's-eye view is not required**; near and far differ in pixel motion but
mapped plane speeds should match for constant driving speed.

If one vehicle at constant speed shows "faster when closer to the camera", the usual causes
are **not** "lack of overhead view" but:

1) World and image points do not match reality (not measured, copied from examples, points
   not on the road surface);
2) The foot point is bbox bottom-center while the vehicle has height, so the implied ground
   contact shifts with range and pose;
3) A single plane is a poor fit (large crown, tight curve, large slope).

Improvements: pick points **on the road**, measure world coordinates; add intrinsics /
ground-plane estimation if needed; or use **virtual gate lines** instead of per-frame pixel
metric scale.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HomographyCalibrator:
    """Compute H from at least four point pairs; map image coordinates to world plane (m).

    For oblique views, place image points on **lane markings / pavement** near true contact
    points; world coordinates must be measured—do not “guess” a rectangle that does not
    match the scene.
    """

    _H: np.ndarray | None = None
    _image_points: np.ndarray | None = None

    @classmethod
    def from_config(cls, calibration: dict[str, Any] | None) -> HomographyCalibrator | None:
        """Build from a config dict; return None if points are missing or invalid."""
        if not calibration:
            return None
        img_pts = calibration.get("image_points")
        world_pts = calibration.get("world_points_meters")
        if not img_pts or not world_pts:
            return None
        if len(img_pts) < 4 or len(world_pts) < 4:
            logger.warning("Calibration needs at least four point pairs; ignoring incomplete calibration.")
            return None
        if len(img_pts) != len(world_pts):
            logger.warning("image_points and world_points_meters length mismatch; ignoring calibration.")
            return None
        try:
            return cls.from_points(img_pts, world_pts)
        except ValueError as e:
            logger.warning("Calibration failed and was ignored: %s", e)
            return None

    @classmethod
    def from_points(
        cls,
        image_points: Sequence[Sequence[float]],
        world_points_meters: Sequence[Sequence[float]],
    ) -> HomographyCalibrator:
        """Compute homography from corresponding point lists."""
        ip = np.asarray(image_points, dtype=np.float32).reshape(-1, 1, 2)
        wp = np.asarray(world_points_meters, dtype=np.float32).reshape(-1, 1, 2)
        if ip.shape[0] < 4 or wp.shape[0] < 4:
            raise ValueError("At least four point pairs are required for homography.")
        H, mask = cv2.findHomography(ip, wp, method=0)
        if H is None:
            raise ValueError("cv2.findHomography did not return a valid matrix.")
        inst = cls(_H=H.astype(np.float64))
        inst._image_points = ip.reshape(-1, 2)
        return inst

    @property
    def is_valid(self) -> bool:
        return self._H is not None

    @property
    def image_points_polygon(self) -> np.ndarray | None:
        """Calibration polygon vertices (N, 2), float, for visualization."""
        if self._image_points is None:
            return None
        return self._image_points.copy()

    def image_to_world(self, point: tuple[float, float]) -> tuple[float, float]:
        """Map image point (x, y) to world plane coordinates (meters)."""
        if self._H is None:
            raise RuntimeError("Calibration is not initialized.")
        x, y = float(point[0]), float(point[1])
        src = np.array([[[x, y]]], dtype=np.float64)
        dst = cv2.perspectiveTransform(src, self._H)
        return float(dst[0, 0, 0]), float(dst[0, 0, 1])
