#!/usr/bin/env python3
"""融合定位节点：订阅 LiDAR / 视觉里程计位姿，输出健康度自适应融合位姿与传感器健康度。

话题
  订阅：/uav/lidar_odom   geometry_msgs/PoseStamped   （FAST-LIVO2 / LiDAR 里程计）
        /uav/visual_odom  geometry_msgs/PoseStamped   （视觉里程计）
  发布：/uav/fused_pose   geometry_msgs/PoseWithCovarianceStamped
        /uav/sensor_health std_msgs/Float32MultiArray  [health_lidar, health_vis]

算法本体在 sim_src/uav_autonomy/fusion.py（ESIKF + NIS 门控 + 健康度缩放 R），
本节点只做话题适配；部署时把 sim_src 加入 PYTHONPATH 或随包安装。
"""
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_msgs.msg import Float32MultiArray

from uav_autonomy.fusion import (ESIKF, SensorHealthTracker, SIGMA_LIDAR, SIGMA_VIS,
                                 Q_ACC, update_with_health)


class FusionNode(Node):
    def __init__(self):
        super().__init__("fusion_node")
        self.declare_parameter("dt", 0.05)
        self.declare_parameter("lidar_sigma", SIGMA_LIDAR)
        self.declare_parameter("visual_sigma", SIGMA_VIS)
        self.dt = float(self.get_parameter("dt").value)
        self.R_l = np.eye(3) * float(self.get_parameter("lidar_sigma").value) ** 2
        self.R_v = np.eye(3) * float(self.get_parameter("visual_sigma").value) ** 2
        self.h_l = SensorHealthTracker()
        self.h_v = SensorHealthTracker()
        self.filt = None
        self.last_stamp = None

        self.create_subscription(PoseStamped, "/uav/lidar_odom", lambda m: self.on_odom(m, "lidar"), 10)
        self.create_subscription(PoseStamped, "/uav/visual_odom", lambda m: self.on_odom(m, "visual"), 10)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, "/uav/fused_pose", 10)
        self.pub_h = self.create_publisher(Float32MultiArray, "/uav/sensor_health", 10)

    def _ensure_filter(self, stamp, p):
        if self.filt is not None:
            dt = (stamp - self.last_stamp) if self.last_stamp is not None else self.dt
            dt = float(np.clip(dt, 1e-3, 0.2))
            self.last_stamp = stamp
            self.filt.dt = dt
            return dt
        self.filt = ESIKF(np.concatenate([p, np.zeros(3)]), np.eye(6) * 1.0, self.dt)
        self.last_stamp = stamp
        return self.dt

    def on_odom(self, msg, kind):
        p = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], float)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        dt = self._ensure_filter(stamp, p)
        self.filt.predict(np.zeros(3), Q_ACC)
        if kind == "lidar":
            update_with_health(self.filt, p, self.R_l, self.h_l, "ours")
        else:
            update_with_health(self.filt, p, self.R_v, self.h_v, "ours")
        # 发布融合位姿
        out = PoseWithCovarianceStamped()
        out.header = msg.header
        out.pose.pose.position.x = float(self.filt.x[0])
        out.pose.pose.position.y = float(self.filt.x[1])
        out.pose.pose.position.z = float(self.filt.x[2])
        out.pose.pose.orientation = msg.pose.orientation
        out.pose.covariance = [0.0] * 36
        for i in range(3):
            for j in range(3):
                out.pose.covariance[i * 6 + j] = float(self.filt.P[i, j])
        self.pub.publish(out)
        h = Float32MultiArray()
        h.data = [float(self.h_l.health()), float(self.h_v.health())]
        self.pub_h.publish(h)


def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
