"""uav_autonomy: 面向城市环境的无人机自主感知与导航规划 —— 核心算法原型包

模块划分（与申报书中三大模块及四项创新点一一对应）：
  fusion.py       多模态融合定位（ESIKF 框架）+ 传感器健康度动态权重（创新点一）
  imm.py          IMM 交互多模型运动预测（创新点三）
  coordinator.py  动态安全阈值协调器（创新点二）
  dbscan.py       点云聚类（动态障碍物检测）
  tracker.py      多目标跟踪 + 运动预测
  world.py        基于 maps/city_test/city_map.txt 的城市仿真环境（含激光雷达仿真）
  planner.py      安全飞行走廊（SFC）+ B 样条局部轨迹优化（MINCO 思路）
  metrics.py      评测指标

本包仅依赖 numpy，可在无 ROS 的普通 PC 上直接运行，用于算法验证与实验复现。
"""

__all__ = [
    "fusion",
    "imm",
    "coordinator",
    "dbscan",
    "tracker",
    "world",
    "planner",
    "metrics",
]
