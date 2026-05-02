"""Video source open, FPS handling, and frame iteration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VideoSource:
    """Thin wrapper around OpenCV VideoCapture: file path, camera index, or RTSP/HTTP URL."""

    source: str | int
    fps_override: float | None = None
    _cap: cv2.VideoCapture | None = None
    _fps: float | None = None

    def open(self) -> None:
        if self._cap is not None:
            return
        src = self.source
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source {self.source!r}. Check path, device index, or stream URL.")
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is not None and fps > 1e-3:
            self._fps = float(fps)
        else:
            self._fps = None
            logger.warning("Could not read a valid FPS from the source.")
        if self.fps_override is not None and self.fps_override > 0:
            self._fps = float(self.fps_override)
            logger.info("Using FPS override: %.3f", self._fps)
        elif self._fps is None:
            self._fps = 25.0
            logger.warning("No FPS from source and no override; defaulting to FPS=25.0 (timestamps may be wrong).")

    @property
    def fps(self) -> float:
        if self._fps is None:
            raise RuntimeError("open() must be called first.")
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """(width, height)."""
        assert self._cap is not None
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def read_frames(self) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_index, bgr_frame) with frame_index starting at 0."""
        assert self._cap is not None
        idx = 0
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            yield idx, frame
            idx += 1

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
