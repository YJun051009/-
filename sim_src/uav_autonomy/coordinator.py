"""动态安全阈值协调器（创新点二）

思路：局部规划器生成的轨迹相对全局参考轨迹的偏离度（横向偏离、曲率变化）
      反映了当前环境中障碍物对飞行的影响程度。协调器在线计算偏离度并调节
      安全阈值（碰撞半径 margin），在“保守绕行”和“贴障通过”之间动态权衡：

    devi = clip(||p_local(t) - p_ref(t)||_∞ / d_ref, 0, 1)
    margin = margin_min + (margin_max - margin_min) * devi

同时提供固定阈值基线，用于闭环对比实验。
"""
from __future__ import annotations

import numpy as np


class DynamicThresholdCoordinator:
    def __init__(self, margin_min=0.20, margin_max=0.55, d_ref=0.9, smooth=0.6):
        self.margin_min = float(margin_min)
        self.margin_max = float(margin_max)
        self.d_ref = float(d_ref)
        self.smooth = float(smooth)   # 一阶低通，避免阈值抖动
        self._margin = float(margin_min)
        self.last_dev = 0.0

    def reset(self, margin=None):
        self._margin = self.margin_min if margin is None else float(margin)
        self.last_dev = 0.0

    def deviation(self, traj_local: np.ndarray, traj_ref: np.ndarray) -> float:
        """两条轨迹（同一时间采样、形状 N×2/3）之间的最大横向偏离（米）。"""
        n = min(len(traj_local), len(traj_ref))
        if n == 0:
            return 0.0
        d = traj_local[:n] - traj_ref[:n]
        return float(np.max(np.linalg.norm(d, axis=1)))

    def update(self, deviation: float) -> float:
        self.last_dev = deviation
        devi = np.clip(deviation / max(self.d_ref, 1e-6), 0.0, 1.0)
        target = self.margin_min + (self.margin_max - self.margin_min) * devi
        self._margin = self.smooth * self._margin + (1.0 - self.smooth) * target
        return float(self._margin)

    @property
    def margin(self):
        return float(self._margin)


class FixedThreshold:
    """固定阈值基线。"""

    def __init__(self, margin=0.35):
        self.margin = float(margin)

    def reset(self, margin=None):
        if margin is not None:
            self.margin = float(margin)

    def update(self, deviation):
        return self.margin
