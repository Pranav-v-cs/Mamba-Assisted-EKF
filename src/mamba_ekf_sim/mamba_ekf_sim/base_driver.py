"""Motor driver for the realistic base (sim.launch.py base:=motor).

Takes /cmd_vel, ramps it like a motor driver, sends wheel velocity set-points to the
force-mode JointControllers over Gazebo transport, and publishes /odom from quantised
encoder counts of the wheel joints (the same topic and message the DiffDrive system
published, so recording and the filters are unchanged). See mamba_ekf_sim.base.
"""

import math
import threading

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Twist
from gz.msgs10.double_pb2 import Double
from gz.msgs10.model_pb2 import Model
from gz.transport13 import Node as GzNode
from nav_msgs.msg import Odometry
from rclpy.node import Node

from mamba_ekf_sim.base import (WHEEL_JOINTS, EncoderOdometry, MotorParams, SetpointLimiter,
                                sample_motor, wheel_speeds)


class BaseDriver(Node):

    def __init__(self):
        super().__init__('base_driver')
        self.declare_parameter('model', 'diff_bot')
        self.declare_parameter('seed', 0)
        self.declare_parameter('randomize', True)
        model = self.get_parameter('model').value
        seed = int(self.get_parameter('seed').value)
        self.params = (sample_motor(seed) if self.get_parameter('randomize').value
                       else MotorParams())
        self.get_logger().info(f'motor parameters (seed {seed}): {self.params.to_dict()}')

        self.lock = threading.Lock()
        self.limiter = SetpointLimiter(self.params)
        self.odom = EncoderOdometry(self.params)
        self.pub_odom = self.create_publisher(Odometry, 'odom', 10)
        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)

        self.gz = GzNode()
        self.wheel_pubs = [self.gz.advertise(f'/model/{model}/joint/{j}/cmd_vel', Double)
                           for j in WHEEL_JOINTS]
        self.gz.subscribe(Model, '/joint_states', self.on_joints)
        self.last_t = None
        self.create_timer(1.0 / self.params.setpoint_rate, self.on_setpoint_tick)

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, msg: Twist):
        with self.lock:
            self.limiter.command(self.now_s(), msg.linear.x, msg.angular.z)

    def on_setpoint_tick(self):
        t = self.now_s()
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        with self.lock:
            v, w = self.limiter.update(t, dt)
        # set-points use the driver's believed geometry, like a real driver
        for pub, omega in zip(self.wheel_pubs, wheel_speeds(
                v, w, self.odom.radius, self.odom.separation)):
            msg = Double()
            msg.data = float(omega)
            pub.publish(msg)

    def on_joints(self, msg: Model):              # Gazebo transport thread
        angles = {j.name: j.axis1.position for j in msg.joint}
        if not all(j in angles for j in WHEEL_JOINTS):
            return
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nsec * 1e-9
        with self.lock:
            if not self.odom.update(t, *(angles[j] for j in WHEEL_JOINTS)):
                return
            o = self.odom
            out = Odometry()
            out.header.stamp = Time(sec=stamp.sec, nanosec=stamp.nsec)
            out.header.frame_id = 'odom'
            out.child_frame_id = 'base_link'
            out.pose.pose.position.x, out.pose.pose.position.y = o.x, o.y
            out.pose.pose.orientation.z, out.pose.pose.orientation.w = _yaw_quat(o.yaw)
            out.twist.twist.linear.x, out.twist.twist.angular.z = o.v, o.w
        self.pub_odom.publish(out)


def _yaw_quat(yaw: float) -> tuple[float, float]:
    return math.sin(yaw / 2), math.cos(yaw / 2)


def main(argv=None):
    rclpy.init(args=argv)
    node = BaseDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
