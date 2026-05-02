"""图像平面到道路平面（米）的单应性标定。

仰角/斜视相机说明
-----------------
单应性描述的是「道路平面」到像平面的投影。只要路面近似平面、且 image_points /
world_points_meters 是**同一平面**上真实对应的点，理论上**不要求**俯视；远近处
的像素位移不同，但经 H 映射后的平面速度应一致。

若明显出现「同一辆车匀速却近大远小」，常见原因不是「缺俯视」，而是：
1) 世界点与图像点几何不对应（未实测、示例 YAML 照抄、点不在路面上）；
2) 代表点用 bbox 底边中心，但车辆有高度，该点对应的路面接触点随距离/姿态变化；
3) 标定区域过大、路拱/弯道使「单平面」近似变差。

改进方向：在画面上只选**落在路面上**的点并实测米制坐标；必要时做相机内参标定
+ 路面平面估计；或改用「双虚拟线」等不依赖逐帧像素尺度的测速方式。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HomographyCalibrator:
    """使用至少 4 对对应点计算 H，将图像坐标映射到世界平面坐标（米）。

    斜视时更应保证：图像点取在**车道标线/路面纹理**等真实接地点附近，世界坐标为
    现场测量的平面坐标；勿用与画面不符的矩形「猜」世界尺度。
    """

    _H: np.ndarray | None = None
    _image_points: np.ndarray | None = None

    @classmethod
    def from_config(cls, calibration: dict[str, Any] | None) -> HomographyCalibrator | None:
        """从配置 dict 构造；缺少有效点时返回 None。"""
        if not calibration:
            return None
        img_pts = calibration.get("image_points")
        world_pts = calibration.get("world_points_meters")
        if not img_pts or not world_pts:
            return None
        if len(img_pts) < 4 or len(world_pts) < 4:
            logger.warning("标定需要至少 4 对点；已忽略不完整标定。")
            return None
        if len(img_pts) != len(world_pts):
            logger.warning("image_points 与 world_points_meters 数量不一致；已忽略标定。")
            return None
        try:
            return cls.from_points(img_pts, world_pts)
        except ValueError as e:
            logger.warning("标定计算失败，已忽略: %s", e)
            return None

    @classmethod
    def from_points(
        cls,
        image_points: Sequence[Sequence[float]],
        world_points_meters: Sequence[Sequence[float]],
    ) -> HomographyCalibrator:
        """使用对应点列表计算单应矩阵。"""
        ip = np.asarray(image_points, dtype=np.float32).reshape(-1, 1, 2)
        wp = np.asarray(world_points_meters, dtype=np.float32).reshape(-1, 1, 2)
        if ip.shape[0] < 4 or wp.shape[0] < 4:
            raise ValueError("至少需要 4 对对应点才能计算单应性。")
        H, mask = cv2.findHomography(ip, wp, method=0)
        if H is None:
            raise ValueError("cv2.findHomography 未能得到有效矩阵。")
        inst = cls(_H=H.astype(np.float64))
        inst._image_points = ip.reshape(-1, 2)
        return inst

    @property
    def is_valid(self) -> bool:
        return self._H is not None

    @property
    def image_points_polygon(self) -> np.ndarray | None:
        """用于可视化的标定多边形顶点 (N, 2)，float。"""
        if self._image_points is None:
            return None
        return self._image_points.copy()

    def image_to_world(self, point: tuple[float, float]) -> tuple[float, float]:
        """将图像点 (x, y) 变换到世界平面坐标（米）。"""
        if self._H is None:
            raise RuntimeError("标定未初始化。")
        x, y = float(point[0]), float(point[1])
        src = np.array([[[x, y]]], dtype=np.float64)
        dst = cv2.perspectiveTransform(src, self._H)
        return float(dst[0, 0, 0]), float(dst[0, 0, 1])
