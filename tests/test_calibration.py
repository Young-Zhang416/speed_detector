"""Tests for HomographyCalibrator image-to-world mapping."""

from __future__ import annotations

import numpy as np

from speed_detector.calibration import HomographyCalibrator


def test_image_to_world_rectangle_corners() -> None:
    """Rectangle corners in image map to known world rectangle within numeric tolerance."""
    image_points = [[0, 0], [100, 0], [100, 50], [0, 50]]
    world_points = [[0, 0], [10, 0], [10, 5], [0, 5]]
    cal = HomographyCalibrator.from_points(image_points, world_points)
    for ip, wp in zip(image_points, world_points, strict=True):
        wx, wy = cal.image_to_world((float(ip[0]), float(ip[1])))
        assert np.isclose(wx, wp[0], rtol=0, atol=1e-3)
        assert np.isclose(wy, wp[1], rtol=0, atol=1e-3)

    # bottom edge midpoint
    mx, my = cal.image_to_world((50.0, 50.0))
    assert np.isclose(mx, 5.0, atol=1e-2)
    assert np.isclose(my, 5.0, atol=1e-2)


def test_image_to_world_interior_point() -> None:
    cal = HomographyCalibrator.from_points(
        [[0, 0], [200, 0], [200, 100], [0, 100]],
        [[0, 0], [20, 0], [20, 10], [0, 10]],
    )
    wx, wy = cal.image_to_world((100.0, 50.0))
    assert np.isclose(wx, 10.0, atol=1e-2)
    assert np.isclose(wy, 5.0, atol=1e-2)
