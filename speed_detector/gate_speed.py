"""Virtual gate (two-line) speed: lines in the image; on-road spacing ``distance_m`` (meters)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

Direction = Literal["1_to_2", "2_to_1", "either"]


def line_cross_value(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """2D cross of directed segment (a->b) with point p; sign indicates which side of the line."""
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax)


def discrete_sign(v: float, eps: float = 1e-6) -> int:
    if v > eps:
        return 1
    if v < -eps:
        return -1
    return 0


def crossed_line(prev_sign: int | None, cur_sign: int) -> bool:
    """True if the point crossed the line between the previous frame and this one (sign flip)."""
    if prev_sign is None or prev_sign == 0 or cur_sign == 0:
        return False
    return prev_sign != cur_sign


@dataclass
class _GateTrackState:
    last_sign1: int | None = None
    last_sign2: int | None = None
    # Next line index (1 or 2) that must be crossed; None = no partial gate measurement yet
    pending_next_line: int | None = None
    pending_t: float | None = None
    smoothed_kmh: float | None = None


class VirtualGateSpeedEstimator:
    """
    Two image lines (each defined by two points) and measured on-road distance ``distance_m``
    between them. When the vehicle reference point crosses the lines in order, compute
    segment-average speed and smooth with EMA.

    ``direction``:
    - ``1_to_2``: must cross ``line_1`` then ``line_2``;
    - ``2_to_1``: must cross ``line_2`` then ``line_1``;
    - ``either``: either line first, then the other (bidirectional).
    """

    def __init__(
        self,
        line_1: tuple[tuple[float, float], tuple[float, float]],
        line_2: tuple[tuple[float, float], tuple[float, float]],
        distance_m: float,
        *,
        direction: Direction = "1_to_2",
        min_dt_s: float = 0.2,
        max_dt_s: float = 300.0,
        min_speed_kmh: float = 2.0,
        max_speed_kmh: float = 180.0,
        ema_alpha: float = 0.35,
    ) -> None:
        (self.l1x1, self.l1y1), (self.l1x2, self.l1y2) = line_1
        (self.l2x1, self.l2y1), (self.l2x2, self.l2y2) = line_2
        self.distance_m = float(distance_m)
        if self.distance_m <= 0:
            raise ValueError("distance_m must be positive.")
        self.direction: Direction = direction
        self.min_dt_s = float(min_dt_s)
        self.max_dt_s = float(max_dt_s)
        self.min_speed_kmh = float(min_speed_kmh)
        self.max_speed_kmh = float(max_speed_kmh)
        self.ema_alpha = float(ema_alpha)
        self._tracks: dict[int, _GateTrackState] = {}

    @classmethod
    def from_config(cls, d: dict[str, Any] | None) -> VirtualGateSpeedEstimator | None:
        if not d or not isinstance(d, dict):
            return None
        l1 = _parse_line(d.get("line_1"))
        l2 = _parse_line(d.get("line_2"))
        dist = d.get("distance_m")
        if l1 is None or l2 is None or dist is None:
            return None
        try:
            dist_f = float(dist)
        except (TypeError, ValueError):
            return None
        direction_raw = d.get("direction", "1_to_2")
        if direction_raw not in ("1_to_2", "2_to_1", "either"):
            logger.warning("Invalid virtual_gates.direction %r; using 1_to_2", direction_raw)
            direction_raw = "1_to_2"
        return cls(
            l1,
            l2,
            dist_f,
            direction=direction_raw,  # type: ignore[arg-type]
            min_dt_s=float(d.get("min_dt_s", 0.2)),
            max_dt_s=float(d.get("max_dt_s", 300.0)),
            min_speed_kmh=float(d.get("min_speed_kmh", 2.0)),
            max_speed_kmh=float(d.get("max_speed_kmh", 180.0)),
            ema_alpha=float(d.get("ema_alpha", 0.35)),
        )

    def update(self, track_id: int, image_xy: tuple[float, float], timestamp_s: float) -> float | None:
        """Update line-crossing state; return current smoothed speed km/h (may still be None)."""
        px, py = float(image_xy[0]), float(image_xy[1])
        ts = float(timestamp_s)
        st = self._tracks.setdefault(track_id, _GateTrackState())

        v1 = line_cross_value(px, py, self.l1x1, self.l1y1, self.l1x2, self.l1y2)
        v2 = line_cross_value(px, py, self.l2x1, self.l2y1, self.l2x2, self.l2y2)
        s1 = discrete_sign(v1)
        s2 = discrete_sign(v2)

        prev1, prev2 = st.last_sign1, st.last_sign2
        c1 = crossed_line(prev1, s1)
        c2 = crossed_line(prev2, s2)
        if s1 != 0:
            st.last_sign1 = s1
        if s2 != 0:
            st.last_sign2 = s2

        if self.direction == "either":
            self._update_either(st, c1, c2, ts)
        elif self.direction == "1_to_2":
            self._update_ordered(st, c1, c2, ts, first_line=1)
        else:
            self._update_ordered(st, c1, c2, ts, first_line=2)

        return st.smoothed_kmh

    def _apply_measurement(self, st: _GateTrackState, dt: float) -> bool:
        if dt <= self.min_dt_s or dt >= self.max_dt_s:
            logger.debug("Gate dt=%.3f s outside (%s, %s); dropped", dt, self.min_dt_s, self.max_dt_s)
            return False
        raw_kmh = (self.distance_m / dt) * 3.6
        if raw_kmh > self.max_speed_kmh:
            logger.debug("Gate speed %.1f km/h above max; dropped", raw_kmh)
            return False
        display = 0.0 if raw_kmh < self.min_speed_kmh else raw_kmh
        if st.smoothed_kmh is None:
            st.smoothed_kmh = display
        else:
            a = self.ema_alpha
            st.smoothed_kmh = a * display + (1.0 - a) * st.smoothed_kmh
        return True

    def _finish_or_clear(self, st: _GateTrackState, dt: float) -> None:
        """After second line is crossed: try to record speed and end this gate cycle."""
        self._apply_measurement(st, dt)
        st.pending_next_line = None
        st.pending_t = None

    def _update_ordered(
        self,
        st: _GateTrackState,
        crossed1: bool,
        crossed2: bool,
        ts: float,
        *,
        first_line: int,
    ) -> None:
        """Ordered mode: cross ``first_line`` (1 or 2), then the other."""
        if first_line == 1:
            if crossed1:
                st.pending_next_line = 2
                st.pending_t = ts
            if crossed2 and st.pending_next_line == 2 and st.pending_t is not None:
                self._finish_or_clear(st, ts - st.pending_t)
            elif crossed2 and st.pending_next_line is None:
                pass
        else:
            if crossed2:
                st.pending_next_line = 1
                st.pending_t = ts
            if crossed1 and st.pending_next_line == 1 and st.pending_t is not None:
                self._finish_or_clear(st, ts - st.pending_t)
            elif crossed1 and st.pending_next_line is None:
                pass

    def _update_either(self, st: _GateTrackState, crossed1: bool, crossed2: bool, ts: float) -> None:
        if crossed1:
            if st.pending_next_line is None:
                st.pending_next_line, st.pending_t = 2, ts
            elif st.pending_next_line == 2:
                st.pending_t = ts
            elif st.pending_next_line == 1 and st.pending_t is not None:
                self._finish_or_clear(st, ts - st.pending_t)
        if crossed2:
            if st.pending_next_line is None:
                st.pending_next_line, st.pending_t = 1, ts
            elif st.pending_next_line == 1:
                st.pending_t = ts
            elif st.pending_next_line == 2 and st.pending_t is not None:
                self._finish_or_clear(st, ts - st.pending_t)


def _parse_line(v: Any) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        return None
    try:
        a, b = v[0], v[1]
        x0, y0 = float(a[0]), float(a[1])
        x1, y1 = float(b[0]), float(b[1])
    except (TypeError, ValueError, IndexError):
        return None
    return ((x0, y0), (x1, y1))
