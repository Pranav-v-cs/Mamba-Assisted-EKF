"""ROS 2 node wrapping the ESEKF Localizer.

Subscribes: IMU, wheel odometry, GPS fix and (optionally) AdaptiveNoise.
Publishes:  fused odometry and the odom -> base_link transform.
With use_adaptive=false it is the fixed-parameter baseline.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import Quaternion, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, NavSatFix
from tf2_ros import TransformBroadcaster

from mamba_ekf.esekf import BG, PX, PY, V, YAW, NoiseParams
from mamba_ekf.imu import planar_imu_msg
from mamba_ekf.localizer import Localizer, LocalizerParams
from mamba_ekf_interfaces.msg import AdaptiveNoise


def yaw_to_quaternion(yaw: float) -> Quaternion:
    return Quaternion(z=float(np.sin(yaw / 2.0)), w=float(np.cos(yaw / 2.0)))


class ESEKFNode(Node):

    def __init__(self):
        super().__init__('esekf_node')
        p = self.declare_parameters('', [
            ('imu_topic', '/imu'),
            ('wheel_odom_topic', '/odom'),
            ('gps_topic', '/gps/fix'),
            ('adaptive_noise_topic', '/mamba/adaptive_noise'),
            ('output_topic', '/odometry/filtered'),
            ('odom_frame', 'odom'),
            ('base_frame', 'base_link'),
            ('publish_tf', True),
            ('use_adaptive', True),
            ('adaptive_timeout', 0.5),      # s; fall back to nominal noise when stale
            ('gps_gate', LocalizerParams.gps_gate),      # chi2(2) 99.9%; <= 0 disables
            ('gps_max_rejections', LocalizerParams.gps_max_rejections),
            ('use_gps_covariance', True),
            ('gps_origin_lat', float('nan')),     # ENU datum [deg]; NaN: the first fix
            ('gps_origin_lon', float('nan')),
            ('imu_gravity_compensation', True),   # see mamba_ekf.imu
            ('gyro_noise', NoiseParams.gyro_noise),
            ('accel_noise', NoiseParams.accel_noise),
            ('gyro_bias_walk', NoiseParams.gyro_bias_walk),
            ('accel_bias_walk', NoiseParams.accel_bias_walk),
            ('wheel_v_std', NoiseParams.wheel_v_std),
            ('wheel_w_std', NoiseParams.wheel_w_std),
            ('gps_std', NoiseParams.gps_std),
        ])
        self.params = {param.name: param.value for param in p}
        noise = NoiseParams(**{k: self.params[k] for k in NoiseParams.__dataclass_fields__})

        self.localizer = Localizer(noise, LocalizerParams(
            gps_gate=self.params['gps_gate'],
            gps_max_rejections=self.params['gps_max_rejections'],
            use_gps_covariance=self.params['use_gps_covariance']))
        origin = (self.params['gps_origin_lat'], self.params['gps_origin_lon'])
        if np.all(np.isfinite(origin)):
            self.localizer.enu.set_origin(*origin)
        self.ekf = self.localizer.ekf
        self.last_adaptive_time = None

        self.odom_pub = self.create_publisher(Odometry, self.params['output_topic'], 10)
        self.tf_broadcaster = TransformBroadcaster(self) if self.params['publish_tf'] else None

        self.create_subscription(Imu, self.params['imu_topic'], self.on_imu,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, self.params['wheel_odom_topic'], self.on_wheel,
                                 qos_profile_sensor_data)
        self.create_subscription(NavSatFix, self.params['gps_topic'], self.on_gps,
                                 qos_profile_sensor_data)
        if self.params['use_adaptive']:
            self.create_subscription(AdaptiveNoise, self.params['adaptive_noise_topic'],
                                     self.on_adaptive, 10)

        self.get_logger().info(
            f"ESEKF started ({'adaptive' if self.params['use_adaptive'] else 'fixed'} noise)")

    def stamp_seconds(self, header) -> float:
        t = Time.from_msg(header.stamp)
        if t.nanoseconds == 0:
            t = self.get_clock().now()
        return t.nanoseconds * 1e-9

    # ---------------------------------------------------------------- callbacks
    def on_imu(self, msg: Imu):
        self.check_adaptive_timeout()
        yaw_rate, accel = planar_imu_msg(msg, self.params['imu_gravity_compensation'])
        self.localizer.on_imu(self.stamp_seconds(msg.header), yaw_rate, accel)
        self.publish(msg.header.stamp)

    def on_wheel(self, msg: Odometry):
        self.localizer.on_wheel(msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def on_gps(self, msg: NavSatFix):
        cov = None
        if msg.position_covariance_type != NavSatFix.COVARIANCE_TYPE_UNKNOWN:
            cov = np.asarray(msg.position_covariance).reshape(3, 3)[:2, :2]
        rejected = self.localizer.gps_rejected
        self.localizer.on_gps(msg.latitude, msg.longitude, cov, msg.status.status)
        if self.localizer.gps_rejected > rejected:
            self.get_logger().warn('GPS fix rejected by innovation gate',
                                   throttle_duration_sec=1.0)

    def on_adaptive(self, msg: AdaptiveNoise):
        self.localizer.set_scales(msg.q_scale, msg.r_wheel_scale, msg.r_gps_scale)
        self.last_adaptive_time = self.get_clock().now()

    def check_adaptive_timeout(self):
        if self.last_adaptive_time is None:
            return
        age = (self.get_clock().now() - self.last_adaptive_time).nanoseconds * 1e-9
        if age > self.params['adaptive_timeout']:
            self.localizer.set_scales()
            self.last_adaptive_time = None
            self.get_logger().warn('adaptive noise stale; reverting to nominal noise')

    # ------------------------------------------------------------------ output
    def publish(self, stamp):
        x, P = self.ekf.x, self.ekf.P
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.params['odom_frame']
        odom.child_frame_id = self.params['base_frame']
        odom.pose.pose.position.x = float(x[PX])
        odom.pose.pose.position.y = float(x[PY])
        odom.pose.pose.orientation = yaw_to_quaternion(x[YAW])
        # 6x6 pose covariance in (x, y, z, roll, pitch, yaw) order
        pose_cov = np.zeros((6, 6))
        idx = [PX, PY, YAW]
        pose_cov[np.ix_([0, 1, 5], [0, 1, 5])] = P[np.ix_(idx, idx)]
        odom.pose.covariance = pose_cov.flatten().tolist()
        odom.twist.twist.linear.x = float(x[V])
        odom.twist.twist.angular.z = float(self.ekf.last_gyro - x[BG])
        self.odom_pub.publish(odom)

        if self.tf_broadcaster is not None:
            tf = TransformStamped()
            tf.header = odom.header
            tf.child_frame_id = odom.child_frame_id
            tf.transform.translation.x = odom.pose.pose.position.x
            tf.transform.translation.y = odom.pose.pose.position.y
            tf.transform.rotation = odom.pose.pose.orientation
            self.tf_broadcaster.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = ESEKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
