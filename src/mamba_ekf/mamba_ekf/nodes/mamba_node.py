"""ROS 2 node running the Mamba dynamics model and mismatch detector.

Samples the latest command, IMU and wheel values at a fixed rate and feeds
them to MambaMonitor, publishing AdaptiveNoise scale factors derived from the
prediction error. Without a model checkpoint it publishes nominal (1.0) scales.
"""

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from mamba_ekf.features import FEATURES
from mamba_ekf.imu import planar_imu_msg
from mamba_ekf.monitor import MambaMonitor, MonitorParams
from mamba_ekf_interfaces.msg import AdaptiveNoise


class MambaNode(Node):

    def __init__(self):
        super().__init__('mamba_node')
        p = self.declare_parameters('', [
            ('imu_topic', '/imu'),
            ('wheel_odom_topic', '/odom'),
            ('cmd_vel_topic', '/cmd_vel'),
            ('adaptive_noise_topic', '/mamba/adaptive_noise'),
            ('imu_gravity_compensation', True),   # must match bag_to_npz
            ('model_path', ''),
            ('device', 'auto'),             # auto | cpu | cuda
            ('rate_hz', 20.0),              # must match the rate used for training
            ('window', 0),                  # 0: use the model's training window
            ('mode', MonitorParams.mode),   # window | stream
            ('ewma_alpha', MonitorParams.ewma_alpha),
            ('threshold', MonitorParams.threshold),
            ('gain', MonitorParams.gain),
            ('max_scale', MonitorParams.max_scale),
        ])
        self.params = {param.name: param.value for param in p}

        self.latest = dict.fromkeys(FEATURES)
        self.monitor = None
        if self.params['model_path']:
            monitor_params = {k: self.params[k] for k in MonitorParams.__dataclass_fields__}
            monitor_params['window'] = monitor_params['window'] or None
            self.monitor = MambaMonitor(self.params['model_path'],
                                        MonitorParams(**monitor_params),
                                        device=self.params['device'])
            if self.monitor.task.uses_gps:
                raise ValueError('models of a GPS task need feedback from the filter and '
                                 'run only in offline replay so far')
            self.get_logger().info(
                f"loaded {self.params['model_path']} ({self.monitor.backend} backend, "
                f"{self.params['mode']} mode on {self.monitor.device})")
            trained_rate = self.monitor.rate_hz
            if trained_rate is not None and abs(trained_rate - self.params['rate_hz']) > 1e-6:
                self.get_logger().warn(
                    f"rate_hz={self.params['rate_hz']} but the model was trained at "
                    f'{trained_rate} Hz')
        else:
            self.get_logger().warn('no model_path given; publishing nominal noise scales')

        self.pub = self.create_publisher(AdaptiveNoise, self.params['adaptive_noise_topic'], 10)
        self.create_subscription(Imu, self.params['imu_topic'], self.on_imu,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, self.params['wheel_odom_topic'], self.on_wheel,
                                 qos_profile_sensor_data)
        self.create_subscription(Twist, self.params['cmd_vel_topic'], self.on_cmd, 10)
        self.create_timer(1.0 / self.params['rate_hz'], self.tick)

    # ---------------------------------------------------------------- callbacks
    def on_imu(self, msg: Imu):
        self.latest['imu_wz'], self.latest['imu_ax'] = planar_imu_msg(
            msg, self.params['imu_gravity_compensation'])

    def on_wheel(self, msg: Odometry):
        self.latest['wheel_v'] = msg.twist.twist.linear.x
        self.latest['wheel_w'] = msg.twist.twist.angular.z

    def on_cmd(self, msg: Twist):
        self.latest['cmd_v'] = msg.linear.x
        self.latest['cmd_w'] = msg.angular.z

    # --------------------------------------------------------------------- tick
    def tick(self):
        if self.latest['cmd_v'] is None:      # robot not commanded yet: assume standstill
            self.latest['cmd_v'] = self.latest['cmd_w'] = 0.0
        if any(v is None for v in self.latest.values()):
            return

        msg = AdaptiveNoise()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.q_scale = msg.r_wheel_scale = msg.r_gps_scale = 1.0
        msg.channel_names = list(self.monitor.targets) if self.monitor is not None else []

        if self.monitor is not None:
            out = self.monitor.push([self.latest[f] for f in FEATURES])
            if out is not None:
                msg.q_scale = out.scales['q_scale']
                msg.r_wheel_scale = out.scales['r_wheel_scale']
                msg.mismatch_score = out.mismatch_score
                msg.channel_mismatch = out.channel_mismatch.tolist()

        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = MambaNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
