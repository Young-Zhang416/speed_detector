"""视频源打开、FPS 与帧迭代。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VideoSource:
    """封装 OpenCV VideoCapture，支持文件、摄像头索引、RTSP/HTTP URL。"""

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
            raise RuntimeError(f"无法打开视频源: {self.source!r}。请检查路径、设备编号或流地址。")
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is not None and fps > 1e-3:
            self._fps = float(fps)
        else:
            self._fps = None
            logger.warning("无法从源读取有效 FPS。")
        if self.fps_override is not None and self.fps_override > 0:
            self._fps = float(self.fps_override)
            logger.info("使用手动指定 FPS: %.3f", self._fps)
        elif self._fps is None:
            self._fps = 25.0
            logger.warning("未提供 FPS 且无法从源读取，默认使用 FPS=25.0（时间戳可能不准）。")

    @property
    def fps(self) -> float:
        if self._fps is None:
            raise RuntimeError("请先调用 open()。")
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """(width, height)。"""
        assert self._cap is not None
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def read_frames(self) -> Iterator[tuple[int, np.ndarray]]:
        """yield (frame_index, bgr_frame)，frame_index 从 0 开始。"""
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
