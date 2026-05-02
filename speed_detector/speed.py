"""Homography path: world-coordinate speed from timestamps with smoothing."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class _TrackBuffer:
    world_x: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    world_y: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    time_s: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    smoothed_kmh: float | None = None


def _window_velocity_m_s(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """
    Per-axis least-squares linear fit of (t, x) and (t, y) over the window → plane velocity (m/s).
    More stable than two-frame finite differences under box jitter.
    """
    n = int(t.size)
    if n < 2:
        return None
    t = t.astype(np.float64, copy=False)
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    t_mean = float(t.mean())
    tc = t - t_mean
    denom = float(np.dot(tc, tc))
    if denom < 1e-15:
        return None
    vx = float(np.dot(tc, x - x.mean())) / denom
    vy = float(np.dot(tc, y - y.mean())) / denom
    return vx, vy


class SpeedEstimator:
    """
    Keep the last N world samples per track; linear regression on time vs. position for speed
    (km/h), then EMA smoothing. Duplicate timestamps keep the last sample only (avoids dt=0 in
    regression). Drops out-of-range speeds; very low speeds display as 0.
    """

    def __init__(
        self,
        window_size: int = 10,
        min_speed_kmh: float = 2.0,
        max_speed_kmh: float = 180.0,
        ema_alpha: float = 0.35,
        min_window_duration_s: float = 0.08,
    ) -> None:
        self.window_size = max(2, int(window_size))
        self.min_speed_kmh = float(min_speed_kmh)
        self.max_speed_kmh = float(max_speed_kmh)
        self.ema_alpha = float(ema_alpha)
        self.min_window_duration_s = float(min_window_duration_s)
        self._buffers: dict[int, _TrackBuffer] = {}

    def _get_buffer(self, track_id: int) -> _TrackBuffer:
        if track_id not in self._buffers:
            self._buffers[track_id] = _TrackBuffer(
                world_x=deque(maxlen=self.window_size),
                world_y=deque(maxlen=self.window_size),
                time_s=deque(maxlen=self.window_size),
            )
        return self._buffers[track_id]

    def update(
        self,
        track_id: int,
        world_xy: tuple[float, float],
        timestamp_s: float,
    ) -> float | None:
        """
        Append one world sample; return current smoothed speed km/h.
        Returns None when this frame does not update speed (keeps last smoothed value internally).
        """
        wx, wy = float(world_xy[0]), float(world_xy[1])
        t = float(timestamp_s)
        buf = self._get_buffer(track_id)

        if buf.time_s and abs(t - buf.time_s[-1]) < 1e-12:
            buf.world_x[-1] = wx
            buf.world_y[-1] = wy
        else:
            buf.world_x.append(wx)
            buf.world_y.append(wy)
            buf.time_s.append(t)

        if len(buf.time_s) < 2:
            return buf.smoothed_kmh

        t_arr = np.fromiter(buf.time_s, dtype=np.float64, count=len(buf.time_s))
        if float(t_arr[-1] - t_arr[0]) < self.min_window_duration_s:
            logger.debug(
                "track %s: window span %.4f s < min_window_duration_s; skip speed update",
                track_id,
                float(t_arr[-1] - t_arr[0]),
            )
            return buf.smoothed_kmh

        x_arr = np.fromiter(buf.world_x, dtype=np.float64, count=len(buf.world_x))
        y_arr = np.fromiter(buf.world_y, dtype=np.float64, count=len(buf.world_y))
        vel = _window_velocity_m_s(t_arr, x_arr, y_arr)
        if vel is None:
            return buf.smoothed_kmh
        vx, vy = vel
        speed_m_s = (vx * vx + vy * vy) ** 0.5
        instant_kmh = speed_m_s * 3.6

        if instant_kmh > self.max_speed_kmh:
            logger.debug("track %s: regression speed %.1f above max; skip", track_id, instant_kmh)
            return buf.smoothed_kmh

        if instant_kmh < self.min_speed_kmh:
            display_instant = 0.0
        else:
            display_instant = instant_kmh

        if buf.smoothed_kmh is None:
            buf.smoothed_kmh = display_instant
        else:
            a = self.ema_alpha
            buf.smoothed_kmh = a * display_instant + (1.0 - a) * buf.smoothed_kmh

        return buf.smoothed_kmh

    def get_smoothed(self, track_id: int) -> float | None:
        buf = self._buffers.get(track_id)
        return buf.smoothed_kmh if buf else None
