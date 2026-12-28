"""启动融合定位节点 + 动态阈值协调器节点。"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="uav_autonomy_ros2",
            executable="fusion_node",
            name="fusion_node",
            output="screen",
            parameters=[{"dt": 0.05}],
        ),
        Node(
            package="uav_autonomy_ros2",
            executable="coordinator_node",
            name="coordinator_node",
            output="screen",
            parameters=[{"margin_min": 0.20, "margin_max": 0.60, "d_ref": 0.35}],
        ),
    ])
