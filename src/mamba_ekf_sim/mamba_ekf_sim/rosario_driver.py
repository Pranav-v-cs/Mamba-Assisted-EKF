"""Driver for the simulated Rosario robot (sim.launch.py base:=rosario).

/cmd_vel (v, w) -> ramped speed and stepper-rate-limited Ackermann steering
(mamba_ekf_sim.rosario_base.AckermannCommander) -> four wheel speed set-points
(electronic differential, driver's believed geometry) and two steering angle
set-points over Gazebo transport. Gazebo /joint_states -> /odom made the way the
Rosario dataset made it (RosarioOdometry: rear-wheel Hall rpm, steering encoder,
Ackermann model with k = 0.95, 10 Hz).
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

from mamba_ekf_sim.rosario_base import (MODEL, STEER_JOINTS, WHEEL_JOINTS, AckermannCommander,
                                        RosarioOdometry, RosarioParams, central_angle,
                                        sample_rosario, steering_angles, wheel_setpoints)


class RosarioDriver(Node):

    def __init__(self):
        super().__init__('rosario_driver')
        self.declare_parameter('model', MODEL)
        self.declare_parameter('seed', 0)
        self.declare_parameter('randomize', True)
        model = self.get_parameter('model').value
        seed = int(self.get_parameter('seed').value)
        self.params = (sample_rosario(seed) if self.get_parameter('randomize').value
                       else RosarioParams())
        self.get_logger().info(f'rosario parameters (seed {seed}): {self.params.to_dict()}')

        self.lock = threading.Lock()
        self.commander = AckermannCommander(self.params)
        self.odom = RosarioOdometry(self.params, seed)
        self.pub_odom = self.create_publisher(Odometry, 'odom', 10)
        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)

        self.gz = GzNode()
        self.wheel_pubs = [self.gz.advertise(f'/model/{model}/joint/{j}/cmd_vel', Double)
                           for j in WHEEL_JOINTS]
        self.steer_pubs = [self.gz.advertise(f'/model/{model}/joint/{j}/cmd_pos', Double)
                           for j in STEER_JOINTS]
        self.gz.subscribe(Model, '/joint_states', self.on_joints)
        self.last_t = None
        self.create_timer(1.0 / self.params.setpoint_rate, self.on_setpoint_tick)

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, msg: Twist):
        with self.lock:
            self.commander.command(self.now_s(), msg.linear.x, msg.angular.z)

    def on_setpoint_tick(self):
        p = self.params
        t = self.now_s()
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        with self.lock:
            v, delta = self.commander.update(t, dt)
            self.odom.set_direction(v)
        # steering linkage: mechanical (true) geometry; wheel speeds: believed geometry
        for pub, angle in zip(self.steer_pubs, steering_angles(delta, p.wheelbase, p.track)):
            _send(pub, angle)
        for pub, omega in zip(self.wheel_pubs, wheel_setpoints(
                v, delta, p.odom_wheelbase, p.driver_track, p.odom_wheel_diameter / 2)):
            _send(pub, omega)

    def on_joints(self, msg: Model):              # Gazebo transport thread
        pos = {j.name: j.axis1.position for j in msg.joint}
        if not all(j in pos for j in WHEEL_JOINTS + STEER_JOINTS):
            return
        p = self.params
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nsec * 1e-9
        delta = central_angle(pos[STEER_JOINTS[0]], pos[STEER_JOINTS[1]], p.wheelbase, p.track)
        with self.lock:
            if not self.odom.update(t, pos['rear_left_wheel_joint'],
                                    pos['rear_right_wheel_joint'], delta):
                return
            o = self.odom
            out = Odometry()
            out.header.stamp = Time(sec=stamp.sec, nanosec=stamp.nsec)
            out.header.frame_id = 'odom'
            out.child_frame_id = 'base_link'
            out.pose.pose.position.x, out.pose.pose.position.y = o.x, o.y
            out.pose.pose.orientation.z = math.sin(o.yaw / 2)
            out.pose.pose.orientation.w = math.cos(o.yaw / 2)
            out.twist.twist.linear.x, out.twist.twist.angular.z = o.v, o.w
        self.pub_odom.publish(out)


def _send(pub, value: float):
    msg = Double()
    msg.data = float(value)
    pub.publish(msg)


def main(argv=None):
    rclpy.init(args=argv)
    node = RosarioDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
