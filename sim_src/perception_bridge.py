#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 感知桥接：双目点云(光学系) + PX4里程计(NED) -> 世界系点云 + ENU里程计(供EGO-Planner)
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry
from std_msgs.msg import Header

def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1; w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2])

def quat_rot(q, v):
    # q: (w,x,y,z), v: (N,3)
    w = q[0]; u = q[1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)

SQ = np.sqrt(0.5)
Q_NED2ENU = np.array([0.0, SQ, SQ, 0.0])   # 世界系 NED->ENU
Q_FRD2FLU = np.array([0.0, 1.0, 0.0, 0.0]) # 机体 FRD->FLU

class PerceptionBridge(Node):
    def __init__(self):
        super().__init__('perception_bridge')
        self.declare_parameter('skip', 4)          # 每4个点取1个，减压
        self.declare_parameter('min_depth', 0.3)   # 最近有效深度(米)
        self.declare_parameter('max_depth', 8.0)   # 最远有效深度(米)
        self.skip = self.get_parameter('skip').value
        self.dmin = self.get_parameter('min_depth').value
        self.dmax = self.get_parameter('max_depth').value

        self.pos_enu = None   # (x,y,z)
        self.q_enu = None     # (w,x,y,z)

        px4_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(VehicleOdometry, '/fmu/out/vehicle_odometry',
                                 self.odom_cb, px4_qos)
        self.create_subscription(PointCloud2, '/points2', self.cloud_cb,
                                 rclpy.qos.qos_profile_sensor_data)

        self.odom_pub = self.create_publisher(Odometry, '/drone_0_odom_enu', 10)
        self.cloud_pub = self.create_publisher(PointCloud2, '/drone_0_cloud_world', 10)
        self.count = 0
        self.get_logger().info('perception_bridge started, waiting for PX4 odometry...')

    def odom_cb(self, msg):
        p = msg.position  # NED
        q = msg.q         # FRD->NED, (w,x,y,z)
        self.pos_enu = np.array([p[1], p[0], -p[2]])
        self.q_enu = quat_mul(quat_mul(Q_NED2ENU, np.array(q)), Q_FRD2FLU)

        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = 'world'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = float(self.pos_enu[0])
        odom.pose.pose.position.y = float(self.pos_enu[1])
        odom.pose.pose.position.z = float(self.pos_enu[2])
        odom.pose.pose.orientation.w = float(self.q_enu[0])
        odom.pose.pose.orientation.x = float(self.q_enu[1])
        odom.pose.pose.orientation.y = float(self.q_enu[2])
        odom.pose.pose.orientation.z = float(self.q_enu[3])
        v = msg.velocity
        odom.twist.twist.linear.x = float(v[1])
        odom.twist.twist.linear.y = float(v[0])
        odom.twist.twist.linear.z = float(-v[2])
        self.odom_pub.publish(odom)

    def xyz_from_cloud(self, msg):
        offs = {f.name: f.offset for f in msg.fields}
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)
        x = buf[:, offs['x']:offs['x']+4].reshape(-1, 4).view(np.float32).ravel()
        y = buf[:, offs['y']:offs['y']+4].reshape(-1, 4).view(np.float32).ravel()
        z = buf[:, offs['z']:offs['z']+4].reshape(-1, 4).view(np.float32).ravel()
        return np.stack([x, y, z], axis=1)

    def cloud_cb(self, msg):
        if self.pos_enu is None:
            return
        pts = self.xyz_from_cloud(msg)[::self.skip]          # 光学系: z前 x右 y下
        depth = pts[:, 2]
        mask = np.isfinite(pts).all(axis=1) & (depth > self.dmin) & (depth < self.dmax)
        pts = pts[mask]
        if pts.shape[0] == 0:
            return
        # 光学系 -> 机体FLU: (x_flu, y_flu, z_flu) = (z_opt, -x_opt, -y_opt)
        pts_flu = np.stack([pts[:, 2], -pts[:, 0], -pts[:, 1]], axis=1)
        pts_world = quat_rot(self.q_enu, pts_flu) + self.pos_enu

        out = PointCloud2()
        out.header = Header()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'world'
        out.height = 1
        out.width = pts_world.shape[0]
        out.is_dense = True
        out.is_bigendian = False
        out.point_step = 12
        out.row_step = 12 * out.width
        out.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)]
        out.data = pts_world.astype(np.float32).tobytes()
        self.cloud_pub.publish(out)

        self.count += 1
        if self.count % 70 == 1:
            self.get_logger().info(f'cloud bridged: {pts_world.shape[0]} pts, pos=({self.pos_enu[0]:.2f},{self.pos_enu[1]:.2f},{self.pos_enu[2]:.2f})')

def main():
    rclpy.init()
    node = PerceptionBridge()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
