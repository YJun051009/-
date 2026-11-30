#!/usr/bin/env python3
# perception_bridge_fastlio.py — FAST-LIO2 版感知桥接（替代双目版 perception_bridge.py）
#
# 输入：/Odometry（FAST-LIO2）、/cloud_registered（FAST-LIO2 世界系点云）、
#       /fmu/out/vehicle_odometry（PX4，仅启动锚定用一帧）
# 输出：/drone_0_odom_enu、/drone_0_cloud_world（话题名与双目版一致，下游 EGO-Planner 零改动）
#
# 机制：启动时抓 FAST-LIO 与 PX4 首帧，计算固定偏移（平移 + yaw），
#       之后把 FAST-LIO 输出整体对齐到 PX4/Gazebo 世界系。
# 用法：悬停稳定 + FAST-LIO2 预热 60~90 秒后启动本节点，看到 ANCHORED 日志即对齐完成。
#       运行前需 source ~/ego_ws/install/setup.bash（依赖 px4_msgs），且 MicroXRCEAgent 在跑。

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from px4_msgs.msg import VehicleOdometry


def yaw_of(w, x, y, z):
    """四元数(wxyz)取绕 z  yaw"""
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def q_mul(a, b):
    """hamilton 积，wxyz"""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def yaw_q(yaw):
    return (float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0)))


class FastlioBridge(Node):
    def __init__(self):
        super().__init__('perception_bridge_fastlio')
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=5)
        self.flio0 = None        # FAST-LIO 首帧 (pos, yaw)
        self.px4_enu0 = None     # PX4 首帧位置（NED→ENU）
        self.px4_yaw0 = None
        self.offset_t = None     # 固定平移偏移
        self.offset_yaw = 0.0
        self._c, self._s = 1.0, 0.0
        self.n = 0
        self.pub_odom = self.create_publisher(Odometry, '/drone_0_odom_enu', 10)
        self.pub_cloud = self.create_publisher(PointCloud2, '/drone_0_cloud_world', 10)
        self.create_subscription(Odometry, '/Odometry', self.cb_flio, qos)
        self.create_subscription(VehicleOdometry, '/fmu/out/vehicle_odometry', self.cb_px4, qos)
        self.create_subscription(PointCloud2, '/cloud_registered', self.cb_cloud, qos)
        self.get_logger().info('fastlio bridge up, waiting for anchor (need PX4 + FLIO first frames)...')

    def cb_px4(self, msg):
        if self.px4_enu0 is not None:
            return
        # PX4 本地坐标 NED → ENU
        self.px4_enu0 = np.array([msg.position[1], msg.position[0], -msg.position[2]])
        yaw_ned = yaw_of(msg.q[0], msg.q[1], msg.q[2], msg.q[3])
        self.px4_yaw0 = np.pi / 2.0 - yaw_ned  # NED 航向 → ENU 航向

    def cb_flio(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        pos = np.array([p.x, p.y, p.z])
        yaw = yaw_of(q.w, q.x, q.y, q.z)
        if self.flio0 is None:
            self.flio0 = (pos.copy(), yaw)
        if self.offset_t is None:
            if self.px4_enu0 is None:
                return  # PX4 首帧还没到，继续等
            self.offset_yaw = float(self.px4_yaw0 - self.flio0[1])
            self._c, self._s = float(np.cos(self.offset_yaw)), float(np.sin(self.offset_yaw))
            fx, fy, fz = self.flio0[0]
            self.offset_t = self.px4_enu0 - np.array(
                [self._c * fx - self._s * fy, self._s * fx + self._c * fy, fz])
            self.get_logger().info(
                'ANCHORED: t=(%.2f, %.2f, %.2f), yaw_offset=%.1f deg'
                % (self.offset_t[0], self.offset_t[1], self.offset_t[2],
                   np.degrees(self.offset_yaw)))
        c, s = self._c, self._s
        out = Odometry()
        out.header.stamp = msg.header.stamp  # 保留 FAST-LIO 原始时间戳，与点云保持一致
        out.header.frame_id = 'world'
        out.child_frame_id = 'base_link'
        out.pose.pose.position.x = c * pos[0] - s * pos[1] + self.offset_t[0]
        out.pose.pose.position.y = s * pos[0] + c * pos[1] + self.offset_t[1]
        out.pose.pose.position.z = pos[2] + self.offset_t[2]
        qw = q_mul(yaw_q(self.offset_yaw), (q.w, q.x, q.y, q.z))
        (out.pose.pose.orientation.w, out.pose.pose.orientation.x,
         out.pose.pose.orientation.y, out.pose.pose.orientation.z) = qw
        # FAST-LIO 的 twist.linear 是 camera_init 世界系速度，只需旋 yaw 对齐
        v = msg.twist.twist.linear
        out.twist.twist.linear.x = c * v.x - s * v.y
        out.twist.twist.linear.y = s * v.x + c * v.y
        out.twist.twist.linear.z = v.z
        self.pub_odom.publish(out)
        self.n += 1
        if self.n % 20 == 0:
            self.get_logger().info('odom bridged: pos=(%.2f, %.2f, %.2f)' % (
                out.pose.pose.position.x, out.pose.pose.position.y,
                out.pose.pose.position.z))

    def cb_cloud(self, msg):
        if self.offset_t is None:
            return
        # Humble 的 read_points 返回结构化 ndarray（itemsize 含对齐填充），
        # 不能直接 cast 成 float32，按字段取列再拼
        arr = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if len(arr) == 0:
            return
        pts = np.column_stack((arr['x'], arr['y'], arr['z'])).astype(np.float32)
        c, s = self._c, self._s
        x = c * pts[:, 0] - s * pts[:, 1] + np.float32(self.offset_t[0])
        y = s * pts[:, 0] + c * pts[:, 1] + np.float32(self.offset_t[1])
        z = pts[:, 2] + np.float32(self.offset_t[2])
        cloud = np.stack((x, y, z), axis=-1).astype(np.float32)
        header = msg.header
        header.frame_id = 'world'
        self.pub_cloud.publish(point_cloud2.create_cloud_xyz32(header, cloud))


def main():
    rclpy.init()
    node = FastlioBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
