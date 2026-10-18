"""ROS 2 node running the Mamba dynamics model and mismatch detector.

Samples the latest command, IMU and wheel values at a fixed rate into a
history buffer, predicts the current step from the previous window, and
publishes AdaptiveNoise scale factors derived from the prediction error.
Without a model checkpoint it publishes nominal (1.0) scales.
"""

from collections import deque

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from mamba_ekf.features import FEATURES, GROUPS, TARGET_IDX, TARGETS
from mamba_ekf.mismatch import MismatchDetector
from mamba_ekf.models import load_checkpoint
from mamba_ekf_interfaces.msg import AdaptiveNoise


class MambaNode(Node):

    def __init__(self):
        super().__init__('mamba_node')
        p = self.declare_parameters('', [
            ('imu_topic', '/imu/data'),
            ('wheel_odom_topic', '/wheel/odom'),
            ('cmd_vel_topic', '/cmd_vel'),
            ('adaptive_noise_topic', '/mamba/adaptive_noise'),
            ('model_path', ''),
            ('device', 'auto'),             # auto | cpu | cuda
            ('rate_hz', 20.0),              # must match the rate used for training
            ('window', 100),
            ('ewma_alpha', 0.1),
            ('threshold', 2.0),
            ('gain', 1.0),
            ('max_scale', 100.0),
        ])
        self.params = {param.name: param.value for param in p}

        self.latest = dict.fromkeys(FEATURES)
        self.buffer = deque(maxlen=self.params['window'] + 1)
        self.model = None
        self.detector = None
        self.load_model(self.params['model_path'])

        self.pub = self.create_publisher(AdaptiveNoise, self.params['adaptive_noise_topic'], 10)
        self.create_subscription(Imu, self.params['imu_topic'], self.on_imu,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, self.params['wheel_odom_topic'], self.on_wheel,
                                 qos_profile_sensor_data)
        self.create_subscription(Twist, self.params['cmd_vel_topic'], self.on_cmd, 10)
        self.create_timer(1.0 / self.params['rate_hz'], self.tick)

    def load_model(self, path: str):
        if not path:
            self.get_logger().warn('no model_path given; publishing nominal noise scales')
            return
        device = self.params['device']
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.model, ckpt = load_checkpoint(path, device=self.device)
        self.mean = ckpt['feature_mean'].to(self.device)
        self.std = ckpt['feature_std'].to(self.device)
        self.detector = MismatchDetector(
            ckpt['residual_std'].numpy(), GROUPS, alpha=self.params['ewma_alpha'],
            threshold=self.params['threshold'], gain=self.params['gain'],
            max_scale=self.params['max_scale'])
        self.get_logger().info(
            f'loaded {path} ({self.model.backend} backend on {self.device})')

    # ---------------------------------------------------------------- callbacks
    def on_imu(self, msg: Imu):
        self.latest['imu_ax'] = msg.linear_acceleration.x
        self.latest['imu_wz'] = msg.angular_velocity.z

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
        self.buffer.append([self.latest[f] for f in FEATURES])

        msg = AdaptiveNoise()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.q_scale = msg.r_wheel_scale = msg.r_gps_scale = 1.0
        msg.channel_names = list(TARGETS)

        if self.model is not None and len(self.buffer) == self.buffer.maxlen:
            window = np.asarray(self.buffer, dtype=np.float32)
            predicted = self.predict(window[:-1])
            scales = self.detector.update(predicted, window[-1, TARGET_IDX])
            msg.q_scale = scales['q_scale']
            msg.r_wheel_scale = scales['r_wheel_scale']
            msg.mismatch_score = max(self.detector.group_scores().values())
            msg.channel_mismatch = self.detector.score.tolist()

        self.pub.publish(msg)

    @torch.no_grad()
    def predict(self, history: np.ndarray) -> np.ndarray:
        x = (torch.from_numpy(history).to(self.device) - self.mean) / self.std
        y = self.model(x.unsqueeze(0))[0, -1]
        idx = torch.tensor(TARGET_IDX, device=self.device)
        return (y * self.std[idx] + self.mean[idx]).cpu().numpy()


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
