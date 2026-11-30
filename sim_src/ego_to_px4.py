#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ego_to_px4: EGO-Planner轨迹指令(ENU) -> PX4 Offboard指令(NED)
# 按键: o=切入Offboard  h=急停切Hold悬停  q=退出节点
import sys, math, threading, termios, tty
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleOdometry
from quadrotor_msgs.msg import PositionCommand

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

class EgoToPx4(Node):
    def __init__(self):
        super().__init__('ego_to_px4')
        qos_be = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                            history=HistoryPolicy.KEEP_LAST, depth=10)
        # 订阅：planner指令 + PX4里程计(NED，直接用作悬停基准)
        self.create_subscription(PositionCommand, '/drone_0_planning/pos_cmd', self.cmd_cb, 10)
        self.create_subscription(VehicleOdometry, '/fmu/out/vehicle_odometry', self.odom_cb, qos_be)
        # 发布：PX4 Offboard 三件套
        self.ocm_pub = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', 10)
        self.sp_pub = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', 10)
        self.vc_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', 10)

        self.pos_ned = None          # 当前位置(NED)
        self.last_cmd = None         # (时刻, pos_ned, vel_ned, acc_ned, yaw_ned)
        self.offboard_active = False
        self.create_timer(0.05, self.loop)   # 20Hz 心跳+设定值
        self.get_logger().info('ego_to_px4 ready. 按键: o=Offboard接管 h=急停Hold q=退出')
        threading.Thread(target=self.keyboard_loop, daemon=True).start()

    def odom_cb(self, msg):
        self.pos_ned = [float(msg.position[0]), float(msg.position[1]), float(msg.position[2])]

    def cmd_cb(self, msg):
        # ENU -> NED: (x,y,z)->(y,x,-z)；yaw: ENU逆时针自东 -> NED顺时针自北
        p = [msg.position.y, msg.position.x, -msg.position.z]
        v = [msg.velocity.y, msg.velocity.x, -msg.velocity.z]
        a = [msg.acceleration.y, msg.acceleration.x, -msg.acceleration.z]
        yaw = wrap(math.pi / 2 - msg.yaw)
        self.last_cmd = (self.get_clock().now(), p, v, a, yaw)

    def send_vehicle_command(self, command, p1=0.0, p2=0.0, p3=0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1, msg.param2, msg.param3 = p1, p2, p3
        msg.target_system, msg.target_component = 1, 1
        msg.source_system, msg.source_component = 1, 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vc_pub.publish(msg)

    def loop(self):
        now = self.get_clock().now()
        ocm = OffboardControlMode()
        ocm.position = True; ocm.velocity = True; ocm.acceleration = True
        ocm.timestamp = int(now.nanoseconds / 1000)
        self.ocm_pub.publish(ocm)

        sp = TrajectorySetpoint()
        use_cmd = False
        if self.offboard_active and self.last_cmd is not None:
            dt = (now - self.last_cmd[0]).nanoseconds / 1e9
            if dt < 0.5:   # watchdog窗口内，用轨迹指令
                use_cmd = True
                _, p, v, a, yaw = self.last_cmd
                sp.position, sp.velocity, sp.acceleration = p, v, a
                sp.yaw = yaw
        if not use_cmd:
            # 待机/断流：以当前位置悬停（切入Offboard前也必须持续流设定值）
            if self.pos_ned is None:
                return
            sp.position = self.pos_ned
            sp.velocity = [0.0, 0.0, 0.0]
            sp.acceleration = [float('nan')] * 3
            sp.yaw = float('nan')
        sp.timestamp = int(now.nanoseconds / 1000)
        self.sp_pub.publish(sp)

    def keyboard_loop(self):
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                ch = sys.stdin.read(1)
                if ch == 'o':
                    self.get_logger().info('请求解锁 + Offboard...')
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
                    self.offboard_active = True
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)  # main=OFFBOARD
                elif ch == 'h':
                    self.get_logger().warn('急停：切 Hold 悬停！')
                    self.offboard_active = False
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 4.0, 3.0)  # AUTO.LOITER=Hold
                elif ch == 'q':
                    self.get_logger().info('退出')
                    rclpy.shutdown()
                    break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

def main():
    rclpy.init()
    rclpy.spin(EgoToPx4())

if __name__ == '__main__':
    main()
