#!/usr/bin/env python3
"""动态阈值协调器节点：订阅局部轨迹偏离度，输出当前安全裕度（碰撞半径）。

话题
  订阅：/uav/traj_deviation  std_msgs/Float32       （局部轨迹到全局参考的最大偏离，m）
  发布：/uav/safety_margin   std_msgs/Float32       （传给局部规划器的安全裕度，m）

算法本体见 sim_src/uav_autonomy/coordinator.py（DynamicThresholdCoordinator）。
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

from uav_autonomy.coordinator import DynamicThresholdCoordinator


class CoordinatorNode(Node):
    def __init__(self):
        super().__init__("coordinator_node")
        self.declare_parameter("margin_min", 0.20)
        self.declare_parameter("margin_max", 0.60)
        self.declare_parameter("d_ref", 0.35)
        self.coord = DynamicThresholdCoordinator(
            margin_min=float(self.get_parameter("margin_min").value),
            margin_max=float(self.get_parameter("margin_max").value),
            d_ref=float(self.get_parameter("d_ref").value),
        )
        self.create_subscription(Float32, "/uav/traj_deviation", self.on_dev, 10)
        self.pub = self.create_publisher(Float32, "/uav/safety_margin", 10)

    def on_dev(self, msg):
        margin = self.coord.update(float(msg.data))
        out = Float32()
        out.data = float(margin)
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = CoordinatorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
