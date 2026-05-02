"""Ultralytics YOLO 道路车辆检测与测速 CLI 库。"""

from speed_detector.calibration import HomographyCalibrator
from speed_detector.gate_speed import VirtualGateSpeedEstimator
from speed_detector.speed import SpeedEstimator

__all__ = [
    "HomographyCalibrator",
    "SpeedEstimator",
    "VirtualGateSpeedEstimator",
]
