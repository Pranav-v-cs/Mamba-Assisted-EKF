"""Relays sensor topics, injecting the disturbances of a scenario file.

    sim -> /imu, /odom, /gps/fix
        -> disturbance_injector
        -> /disturbed/imu, /disturbed/odom, /disturbed/gps/fix -> estimator
                                                   + /disturbance/active (labels)

Scenario time starts at the first received sensor message. With an empty
scenario_file the node is a pure pass-through.
"""

import copy

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, NavSatFix

from mamba_ekf.disturbances import DisturbanceInjector
from mamba_ekf_interfaces.msg import DisturbanceState


class DisturbanceInjectorNode(Node):

    def __init__(self):
        super().__init__('disturbance_injector')
        p = self.declare_parameters('', [
            ('scenario_file', ''),
            ('imu_topic', '/imu'),
            ('wheel_odom_topic', '/odom'),
            ('gps_topic', '/gps/fix'),
            ('output_prefix', '/disturbed'),
            ('labels_topic', '/disturbance/active'),
            ('labels_rate_hz', 10.0),
        ])
        self.params = {param.name: param.value for param in p}

        path = self.params['scenario_file']
        self.injector = (DisturbanceInjector.from_yaml(path) if path
                         else DisturbanceInjector([]))
        for e in self.injector.events:
            self.get_logger().info(f'{e.name}: {e.type} at {e.start:.1f}s for {e.duration:.1f}s')

        self.t0 = None
        self.last_active = []
        prefix = self.params['output_prefix'].rstrip('/')
        self.imu_pub = self.relay(Imu, 'imu_topic', prefix, self.on_imu)
        self.wheel_pub = self.relay(Odometry, 'wheel_odom_topic', prefix, self.on_wheel)
        self.gps_pub = self.relay(NavSatFix, 'gps_topic', prefix, self.on_gps)
        self.labels_pub = self.create_publisher(DisturbanceState, self.params['labels_topic'], 10)
        self.create_timer(1.0 / self.params['labels_rate_hz'], self.publish_labels)

    def relay(self, msg_type, param, prefix, callback):
        topic = self.params[param]
        self.create_subscription(msg_type, topic, callback, qos_profile_sensor_data)
        return self.create_publisher(msg_type, prefix + '/' + topic.lstrip('/'),
                                     qos_profile_sensor_data)

    def scenario_time(self, header=None) -> float:
        t = Time.from_msg(header.stamp) if header is not None else Time()
        if t.nanoseconds == 0:
            t = self.get_clock().now()
        seconds = t.nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = seconds
            self.get_logger().info('scenario started')
        return seconds - self.t0

    # ---------------------------------------------------------------- callbacks
    def on_imu(self, msg: Imu):
        t = self.scenario_time(msg.header)
        out = copy.deepcopy(msg)
        out.angular_velocity.z, out.linear_acceleration.x = self.injector.imu(
            t, msg.angular_velocity.z, msg.linear_acceleration.x)
        self.imu_pub.publish(out)

    def on_wheel(self, msg: Odometry):
        t = self.scenario_time(msg.header)
        result = self.injector.wheel(t, msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        if result is None:
            return
        out = copy.deepcopy(msg)
        out.twist.twist.linear.x, out.twist.twist.angular.z = result
        self.wheel_pub.publish(out)

    def on_gps(self, msg: NavSatFix):
        t = self.scenario_time(msg.header)
        result = self.injector.gps(t, msg.latitude, msg.longitude)
        if result is None:
            return
        out = copy.deepcopy(msg)
        out.latitude, out.longitude = result
        self.gps_pub.publish(out)

    def publish_labels(self):
        if self.t0 is None:
            return
        t = self.scenario_time()
        active = self.injector.active_names(t)
        if active != self.last_active:
            self.get_logger().info(f't={t:.1f}s active: {active or "none"}')
            self.last_active = active
        msg = DisturbanceState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.scenario_time = t
        msg.active = active
        msg.types = self.injector.active_types(t)
        self.labels_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DisturbanceInjectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
