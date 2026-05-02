"""Ultralytics YOLO road vehicle detection and speed estimation package."""

from speed_detector.calibration import HomographyCalibrator
from speed_detector.gate_speed import VirtualGateSpeedEstimator
from speed_detector.speed import SpeedEstimator

__all__ = [
    "HomographyCalibrator",
    "SpeedEstimator",
    "VirtualGateSpeedEstimator",
]
