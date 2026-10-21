
import rclpy
from geometry_msgs.msg import PoseStamped
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GzNode
from rclpy.node import Node


class GroundTruthPublisher(Node):
    def __init__(self):
        super().__init__('ground_truth')
        self.declare_parameter('world', 'default')
        self.declare_parameter('model', 'diff_bot')
        self.declare_parameter('frame_id', 'world')
        world = self.get_parameter('world').value
        self._model = self.get_parameter('model').value
        self._frame_id = self.get_parameter('frame_id').value
        self._pub = self.create_publisher(PoseStamped, 'ground_truth/pose', 10)
        self._gz = GzNode()
        self._gz.subscribe(Pose_V, f'/world/{world}/pose/info', self._on_poses)
        self.get_logger().info(f'Publishing ground truth for model "{self._model}"')

    def _on_poses(self, msg):
        for pose in msg.pose:
            if pose.name != self._model:
                continue
            out = PoseStamped()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = self._frame_id
            out.pose.position.x = pose.position.x
            out.pose.position.y = pose.position.y
            out.pose.position.z = pose.position.z
            out.pose.orientation.x = pose.orientation.x
            out.pose.orientation.y = pose.orientation.y
            out.pose.orientation.z = pose.orientation.z
            out.pose.orientation.w = pose.orientation.w
            self._pub.publish(out)
            return


def main(argv=None):
    rclpy.init(args=argv)
    node = GroundTruthPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
