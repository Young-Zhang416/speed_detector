"""SpeedEstimator 速度与过滤逻辑测试。"""

from __future__ import annotations

import math

from speed_detector.speed import SpeedEstimator


def test_two_points_known_speed_kmh() -> None:
    """100 m 用 5 s 走完 -> 20 m/s -> 72 km/h。"""
    est = SpeedEstimator(window_size=10, min_speed_kmh=0.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    v = est.update(1, (100.0, 0.0), 5.0)
    assert v is not None
    expected = (100.0 / 5.0) * 3.6
    assert math.isclose(v, expected, rel_tol=1e-6)


def test_dt_non_positive_skipped() -> None:
    """相邻点时间相同则跳过瞬时速度；下一有效段仍正常计算。"""
    est = SpeedEstimator(window_size=10, min_speed_kmh=0.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    est.update(1, (5.0, 0.0), 0.0)  # dt=0 -> 跳过瞬时
    v = est.update(1, (10.0, 0.0), 1.0)
    assert v is not None
    # (5,0)->(10,0)，1 s 内 5 m -> 18 km/h
    assert math.isclose(v, 18.0, rel_tol=1e-5)


def test_max_speed_filtered() -> None:
    est = SpeedEstimator(window_size=10, min_speed_kmh=0.0, max_speed_kmh=50.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    v = est.update(1, (1000.0, 0.0), 0.1)  # 极高瞬时速度，应被丢弃
    assert v is None  # 不参与 EMA，平滑速度仍为未建立


def test_min_speed_shows_zero() -> None:
    est = SpeedEstimator(window_size=10, min_speed_kmh=10.0, max_speed_kmh=200.0, ema_alpha=1.0)
    est.update(1, (0.0, 0.0), 0.0)
    v = est.update(1, (1.0, 0.0), 10.0)  # 0.1 m / 10 s = 0.01 m/s -> 0.036 km/h < 2
    assert v is not None
    assert v == 0.0


def test_window_regression_uniform_motion_kmh() -> None:
    """每帧 10 m/s 沿 x；窗口回归合速度应接近 36 km/h。"""
    est = SpeedEstimator(window_size=12, min_speed_kmh=0.0, ema_alpha=1.0, min_window_duration_s=0.0)
    dt = 0.1
    for k in range(12):
        est.update(1, (10.0 * k * dt, 0.0), k * dt)
    v = est.get_smoothed(1)
    assert v is not None
    assert math.isclose(v, 36.0, rel_tol=1e-5)
