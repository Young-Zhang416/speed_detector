"""Tests for virtual gate (two-line) speed logic."""

from __future__ import annotations

import math

from speed_detector.gate_speed import VirtualGateSpeedEstimator, crossed_line, discrete_sign, line_cross_value


def test_line_cross_value_vertical() -> None:
    """Vertical line x=0: signs differ for x<0 vs x>0."""
    v_left = line_cross_value(-1.0, 50.0, 0.0, 0.0, 0.0, 100.0)
    v_right = line_cross_value(1.0, 50.0, 0.0, 0.0, 0.0, 100.0)
    assert discrete_sign(v_left) * discrete_sign(v_right) == -1


def test_gate_1_to_2_known_speed() -> None:
    """Vertical line1 x=0, line2 x=100, 10 m spacing; cross at t=1 and t=3 -> dt=2 -> 18 km/h."""
    line_1 = ((0.0, 0.0), (0.0, 100.0))
    line_2 = ((100.0, 0.0), (100.0, 100.0))
    est = VirtualGateSpeedEstimator(
        line_1,
        line_2,
        10.0,
        direction="1_to_2",
        min_dt_s=0.01,
        max_dt_s=100.0,
        min_speed_kmh=0.0,
        ema_alpha=1.0,
    )
    est.update(7, (-10.0, 50.0), 0.0)
    est.update(7, (5.0, 50.0), 1.0)
    est.update(7, (50.0, 50.0), 2.0)
    v = est.update(7, (105.0, 50.0), 3.0)
    assert v is not None
    assert math.isclose(v, 18.0, rel_tol=1e-6)


def test_crossed_line_requires_sign_flip() -> None:
    assert crossed_line(None, 1) is False
    assert crossed_line(1, 0) is False
    assert crossed_line(1, -1) is True


def test_gate_either_direction() -> None:
    line_1 = ((0.0, 0.0), (0.0, 100.0))
    line_2 = ((100.0, 0.0), (100.0, 100.0))
    est = VirtualGateSpeedEstimator(
        line_1,
        line_2,
        10.0,
        direction="either",
        min_dt_s=0.01,
        ema_alpha=1.0,
        min_speed_kmh=0.0,
    )
    # cross line2 first, then line1
    est.update(1, (150.0, 50.0), 0.0)
    est.update(1, (50.0, 50.0), 1.0)  # cross line2
    v = est.update(1, (-5.0, 50.0), 3.0)  # cross line1, dt=2
    assert v is not None
    assert math.isclose(v, 18.0, rel_tol=1e-6)
