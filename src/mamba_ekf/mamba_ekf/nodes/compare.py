"""Live side-by-side comparison of estimators against ground truth (demo).

Subscribes to the ground truth and to the fused odometry of each estimator in
``estimators`` (name -> topic), and publishes for RViz, in the ground-truth frame:

    /demo/path/ground_truth, /demo/path/<name>     nav_msgs/Path
    /demo/error/<name>                             std_msgs/Float64, position error [m]
    /demo/overlay                                  visualization_msgs/MarkerArray (text)
    TF <gt frame> -> robot                         ground-truth pose, for a following view

Estimates are compared as published when the estimators use the simulator's
datum (gps_origin_lat/lon). Otherwise (align_at_start) their ENU origin is the first
GPS fix, and each is shifted by the ground-truth position when it starts; the
first fix's noise then remains as a constant offset. Prints the RMSEs on exit.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Float64
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from mamba_ekf_interfaces.msg import AdaptiveNoise, DisturbanceState

# match config/demo.rviz
GT_COLOR = (0.24, 0.78, 0.31)
COLORS = [(0.9, 0.3, 0.2), (0.2, 0.5, 1.0), (0.6, 0.3, 0.8), (0.9, 0.7, 0.1)]


class Track:

    def __init__(self, node, name, label, color):
        self.name, self.label, self.color = name, label, color
        self.offset = None
        self.last = None                    # latest Odometry
        self.err = None
        self.sq_sum, self.n = 0.0, 0
        self.path = Path()
        self.path_pub = node.create_publisher(Path, f'/demo/path/{name}', 10)
        self.err_pub = node.create_publisher(Float64, f'/demo/error/{name}', 10)

    @property
    def rmse(self):
        return np.sqrt(self.sq_sum / self.n) if self.n else float('nan')


class CompareNode(Node):

    def __init__(self):
        super().__init__('demo_compare')
        p = self.declare_parameters('', [
            ('gt_topic', '/ground_truth/pose'),
            ('estimator_names', ['baseline', 'adaptive']),
            ('estimator_topics', ['/baseline/odometry/filtered', '/adaptive/odometry/filtered']),
            ('estimator_labels', ['ESEKF (fixed noise)', 'Mamba-AESEKF']),
            ('adaptive_noise_topic', '/mamba/adaptive_noise'),
            ('labels_topic', '/disturbance/active'),
            ('align_at_start', True),       # false: estimates already in the GT frame
            ('path_period', 0.2),           # s between path poses
            ('overlay_offset', [0.0, 12.0, 1.0]),   # text position from the robot [m]
            ('robot_frame', 'robot'),
        ])
        self.params = {param.name: param.value for param in p}
        names, topics = self.params['estimator_names'], self.params['estimator_topics']
        labels = self.params['estimator_labels']
        if not len(names) == len(topics) == len(labels):
            raise ValueError('estimator_names, _topics and _labels must have equal length')

        self.gt = None                      # latest ground-truth PoseStamped
        self.gt_path = Path()
        self.gt_path_pub = self.create_publisher(Path, '/demo/path/ground_truth', 10)
        self.tracks = [Track(self, n, lab, COLORS[i % len(COLORS)])
                       for i, (n, lab) in enumerate(zip(names, labels))]
        for track, topic in zip(self.tracks, topics):
            self.create_subscription(Odometry, topic,
                                     lambda msg, tr=track: self.on_estimate(tr, msg), 10)
        self.create_subscription(PoseStamped, self.params['gt_topic'], self.on_gt, 10)
        self.noise = None
        self.create_subscription(AdaptiveNoise, self.params['adaptive_noise_topic'],
                                 self.on_noise, 10)
        self.active = []
        self.create_subscription(DisturbanceState, self.params['labels_topic'],
                                 self.on_labels, 10)
        self.overlay_pub = self.create_publisher(MarkerArray, '/demo/overlay', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_timer(self.params['path_period'], self.tick)
        self.create_timer(10.0, self.log_summary)

    # ---------------------------------------------------------------- callbacks
    def on_gt(self, msg: PoseStamped):
        self.gt = msg
        tf = TransformStamped()
        tf.header = msg.header
        tf.child_frame_id = self.params['robot_frame']
        p, q = msg.pose.position, msg.pose.orientation
        tf.transform.translation.x, tf.transform.translation.y = p.x, p.y
        tf.transform.translation.z = p.z
        tf.transform.rotation = q
        self.tf_broadcaster.sendTransform(tf)

    def on_noise(self, msg: AdaptiveNoise):
        self.noise = msg

    def on_labels(self, msg: DisturbanceState):
        self.active = list(msg.active)

    def on_estimate(self, track: Track, msg: Odometry):
        if self.gt is None:
            return
        gt = self.gt.pose.position
        if track.offset is None:
            track.offset = (np.array([gt.x, gt.y]) if self.params['align_at_start']
                            else np.zeros(2))
            self.get_logger().info(f'{track.label}: offset ({track.offset[0]:.2f}, '
                                   f'{track.offset[1]:.2f})')
        est = msg.pose.pose.position
        track.err = float(np.hypot(est.x + track.offset[0] - gt.x,
                                   est.y + track.offset[1] - gt.y))
        track.sq_sum += track.err ** 2
        track.n += 1
        track.last = msg
        track.err_pub.publish(Float64(data=track.err))

    # ------------------------------------------------------------------ output
    def tick(self):
        if self.gt is None:
            return
        frame, stamp = self.gt.header.frame_id, self.gt.header.stamp
        self.gt_path.header.frame_id, self.gt_path.header.stamp = frame, stamp
        self.gt_path.poses.append(self.gt)
        self.gt_path_pub.publish(self.gt_path)
        for track in self.tracks:
            if track.last is None:
                continue
            pose = PoseStamped()
            pose.header.frame_id, pose.header.stamp = frame, stamp
            pose.pose.orientation = track.last.pose.pose.orientation
            pose.pose.position.x = track.last.pose.pose.position.x + track.offset[0]
            pose.pose.position.y = track.last.pose.pose.position.y + track.offset[1]
            pose.pose.position.z = self.gt.pose.position.z
            track.path.header = pose.header
            track.path.poses.append(pose)
            track.path_pub.publish(track.path)
        self.overlay_pub.publish(self.overlay(frame, stamp))

    def overlay(self, frame, stamp) -> MarkerArray:
        """One text line per marker, coloured like its path (a legend for RViz)."""
        lines = [('Ground truth (simulator)', GT_COLOR)]
        for track in self.tracks:
            if track.err is not None:
                lines.append((f'{track.label}: error {track.err:5.2f} m   '
                              f'RMSE {track.rmse:5.2f} m', track.color))
        if self.noise is not None:
            lines.append((f'Mamba noise scale: IMU Q x{self.noise.q_scale:.1f}   '
                           f'wheel R x{self.noise.r_wheel_scale:.1f}', (1.0, 1.0, 1.0)))
        lines.append(('disturbance: ' + (', '.join(self.active) if self.active else 'none'),
                      (1.0, 0.45, 0.45) if self.active else (1.0, 1.0, 1.0)))
        p, (dx, dy, dz) = self.gt.pose.position, self.params['overlay_offset']
        size = 0.7
        markers = []
        for i, (text, color) in enumerate(lines):
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.ns, m.id, m.type, m.action = 'demo', i, Marker.TEXT_VIEW_FACING, Marker.ADD
            m.pose.position.x = p.x + dx
            m.pose.position.y = p.y + dy - 1.3 * size * i      # top-down view: north is up
            m.pose.position.z = p.z + dz
            m.pose.orientation.w = 1.0
            m.scale.z = size
            m.color.r, m.color.g, m.color.b = color
            m.color.a = 1.0
            m.text = text
            markers.append(m)
        return MarkerArray(markers=markers)

    def log_summary(self):
        parts = [f'{t.label} RMSE {t.rmse:.2f} m' for t in self.tracks if t.n]
        if parts:
            self.get_logger().info(' | '.join(parts))


def main(args=None):
    rclpy.init(args=args)
    node = CompareNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.log_summary()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
