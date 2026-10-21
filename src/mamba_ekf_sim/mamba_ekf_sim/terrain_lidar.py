import json
import math
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from PIL import Image
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class TerrainLidar(Node):
    def __init__(self):
        super().__init__('terrain_lidar')
        self.declare_parameter('params_json', '')
        self.declare_parameter('mount_x', 0.1)
        self.declare_parameter('mount_z', 0.2)
        self.declare_parameter('rate_hz', 10.0)
        self.declare_parameter('samples', 360)
        self.declare_parameter('range_max', 30.0)
        self.declare_parameter('range_min', 0.1)
        params_path = Path(self.get_parameter('params_json').value)
        self._params = json.loads(params_path.read_text())
        self._heights = np.asarray(Image.open(params_path.with_suffix('.png')), dtype=float) / 65535 * self._params['amplitude_m']
        self._mount_x = self.get_parameter('mount_x').value
        self._mount_z = self.get_parameter('mount_z').value
        self._samples = self.get_parameter('samples').value
        self._range_max = self.get_parameter('range_max').value
        self._range_min = self.get_parameter('range_min').value
        self._pose = None
        self._steps = np.arange(self._range_min, self._range_max, 0.05)
        self._angles = np.linspace(-math.pi, math.pi, self._samples, endpoint=False)
        self._pub = self.create_publisher(LaserScan, 'scan', 10)
        self.create_subscription(PoseStamped, 'ground_truth/pose', self._on_pose, 10)
        self.create_timer(1.0 / self.get_parameter('rate_hz').value, self._tick)

    def _on_pose(self, msg):
        self._pose = msg.pose

    def _terrain_height(self, x, y):
        size, res = self._params['size_m'], self._params['resolution']
        col = np.clip(np.rint((x + size / 2) / size * (res - 1)).astype(int), 0, res - 1)
        row = np.clip(np.rint((y + size / 2) / size * (res - 1)).astype(int), 0, res - 1)
        return self._heights[row, col]

    def _tick(self):
        if self._pose is None:
            return
        pose = self._pose
        yaw = math.atan2(2 * (pose.orientation.w * pose.orientation.z + pose.orientation.x * pose.orientation.y),
                         1 - 2 * (pose.orientation.y ** 2 + pose.orientation.z ** 2))
        base_x, base_y, base_z = pose.position.x, pose.position.y, pose.position.z
        ox = base_x + self._mount_x * math.cos(yaw)
        oy = base_y + self._mount_x * math.sin(yaw)
        ray_z = base_z + self._mount_z

        headings = yaw + self._angles
        xs = ox + np.outer(np.cos(headings), self._steps)
        ys = oy + np.outer(np.sin(headings), self._steps)
        hit = self._terrain_height(xs, ys) >= ray_z
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        ranges = np.where(first >= 0, self._steps[np.maximum(first, 0)], np.inf)

        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'lidar_link'
        msg.angle_min = -math.pi
        msg.angle_max = math.pi - 2 * math.pi / self._samples
        msg.angle_increment = 2 * math.pi / self._samples
        msg.range_min = self._range_min
        msg.range_max = self._range_max
        msg.ranges = ranges.astype(float).tolist()
        self._pub.publish(msg)


def main(argv=None):
    rclpy.init(args=argv)
    node = TerrainLidar()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
