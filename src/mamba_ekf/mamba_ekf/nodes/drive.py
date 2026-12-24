"""Drives the simulated robot with seeded random commands (data collection).

Publishes /cmd_vel at a fixed rate from mamba_ekf.driving.RandomDriver, using the
ground-truth pose only to stay on the terrain. Exits after ``duration`` seconds of
simulation time (0 = run forever), which collect.launch.py uses to end a run.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node

from mamba_ekf.driving import DriveParams, RandomDriver, profile_params
from mamba_ekf.world import arena_half_size, load_world


class DriveNode(Node):

    def __init__(self):
        super().__init__('drive')
        p = self.declare_parameters('', [
            ('cmd_vel_topic', '/cmd_vel'),
            ('gt_topic', '/ground_truth/pose'),
            ('rate_hz', 20.0),
            ('seed', 0),
            ('duration', 0.0),             # s of sim time; 0 = forever
            ('world_json', ''),            # sets the arena size
            ('profile', 'nominal'),        # driving.PROFILES; overrides the params below
            *[(name, getattr(DriveParams, name)) for name in DriveParams.__dataclass_fields__],
        ])
        self.params = {param.name: param.value for param in p}
        drive = DriveParams(**{k: self.params[k] for k in DriveParams.__dataclass_fields__})
        drive = profile_params(self.params['profile'], drive)
        if self.params['world_json']:
            drive.arena_half = arena_half_size(load_world(self.params['world_json']))
        self.driver = RandomDriver(drive, seed=self.params['seed'])
        self.pose = None
        self.start = None
        self.done = False

        self.pub = self.create_publisher(Twist, self.params['cmd_vel_topic'], 10)
        self.create_subscription(PoseStamped, self.params['gt_topic'], self.on_pose, 10)
        self.create_timer(1.0 / self.params['rate_hz'], self.tick)

    def on_pose(self, msg: PoseStamped):
        q = msg.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))
        self.pose = (msg.pose.position.x, msg.pose.position.y, float(yaw))

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now == 0.0:                     # waiting for /clock
            return
        if self.start is None:
            self.start = now
            self.get_logger().info(f"driving (seed {self.params['seed']}, "
                                   f"arena half-size {self.driver.p.arena_half:.0f} m)")
        elapsed = now - self.start
        if self.params['duration'] > 0.0 and elapsed >= self.params['duration']:
            self.pub.publish(Twist())
            self.done = True
            return
        v, w = self.driver.command(elapsed, self.pose)
        msg = Twist()
        msg.linear.x, msg.angular.z = v, w
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = DriveNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
        node.get_logger().info('drive finished')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
