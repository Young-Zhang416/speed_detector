"""Tests for SpeedEstimator speed and filtering."""

from __future__ import annotations

import math

from speed_detector.speed import SpeedEstimator


def test_two_points_known_speed_kmh() -> None:
    """100 m in 5 s -> 20 m/s -> 72 km/h (with regression window)."""
    est = SpeedEstimator(window_size=10, min_speed_kmh=0.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    v = est.update(1, (100.0, 0.0), 5.0)
    assert v is not None
    expected = (100.0 / 5.0) * 3.6
    assert math.isclose(v, expected, rel_tol=1e-6)


def test_dt_non_positive_skipped() -> None:
    """Zero dt between samples skips that segment; next valid segment still works."""
    est = SpeedEstimator(window_size=10, min_speed_kmh=0.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    est.update(1, (5.0, 0.0), 0.0)  # dt=0 -> skip
    v = est.update(1, (10.0, 0.0), 1.0)
    assert v is not None
    # (5,0)->(10,0) in 1 s: 5 m/s -> 18 km/h
    assert math.isclose(v, 18.0, rel_tol=1e-5)


def test_max_speed_filtered() -> None:
    est = SpeedEstimator(window_size=10, min_speed_kmh=0.0, max_speed_kmh=50.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    v = est.update(1, (1000.0, 0.0), 0.1)  # absurd speed -> dropped
    assert v is None  # smoothed speed not established


def test_min_speed_shows_zero() -> None:
    est = SpeedEstimator(window_size=10, min_speed_kmh=10.0, max_speed_kmh=200.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    v = est.update(1, (1.0, 0.0), 10.0)  # 0.1 m / 10 s -> below min -> 0
    assert v is not None
    assert v == 0.0


def test_window_regression_uniform_motion_kmh() -> None:
    """10 m/s along x each frame; window regression ~ 36 km/h."""
    est = SpeedEstimator(window_size=12, min_speed_kmh=0.0, ema_alpha=1.0, min_window_duration_s=0.0)
    dt = 0.1
    for k in range(12):
        est.update(1, (10.0 * k * dt, 0.0), k * dt)
    v = est.get_smoothed(1)
    assert v is not None
    assert math.isclose(v, 36.0, rel_tol=1e-5)
