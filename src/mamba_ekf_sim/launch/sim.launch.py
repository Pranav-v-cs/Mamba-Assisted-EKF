import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from mamba_ekf_sim.terrain.generate_world import height_at


def _robot_nodes(context):
    world = LaunchConfiguration('world').perform(context)
    params_json = os.path.splitext(world)[0] + '.json'
    x = float(LaunchConfiguration('x').perform(context))
    y = float(LaunchConfiguration('y').perform(context))
    z = LaunchConfiguration('z').perform(context)
    if not z:
        z = str(height_at(params_json, x, y) + 0.5)
    nodes = [Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', LaunchConfiguration('model_file').perform(context),
            '-name', 'diff_bot',
            '-x', str(x), '-y', str(y), '-z', z,
        ],
        output='screen',
    )]
    nodes.append(Node(
            package='mamba_ekf_sim',
            executable='terrain_lidar',
            parameters=[{'params_json': params_json, 'use_sim_time': True}],
            output='screen',
        ))
    return nodes


def generate_launch_description():
    pkg_share = get_package_share_directory('mamba_ekf_sim')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    world = LaunchConfiguration('world')

    # macOS cannot run gz server and GUI in one process; open the GUI with `gz sim -g`.
    # headless:=true runs the server only on any platform (batch data collection).
    is_macos = sys.platform == 'darwin'
    server_only = PythonExpression(["'-s ' if ", str(is_macos), " or '",
                                    LaunchConfiguration('headless'), "' == 'true' else ''"])

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': [server_only, '-r ', world]}.items(),
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/gps/fix@sensor_msgs/msg/NavSatFix[gz.msgs.NavSat',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
        ],
        output='screen',
    )

    ground_truth = Node(
        package='mamba_ekf_sim',
        executable='ground_truth',
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', description='Absolute path to a generated world SDF'),
        DeclareLaunchArgument('headless', default_value='false', description='server only, no GUI'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='', description='Spawn height; default is terrain height + 0.5 m'),
        DeclareLaunchArgument(
            'model_file',
            default_value=os.path.join(pkg_share, 'models', 'diff_bot', 'model.sdf'),
        ),
        gz_sim,
        OpaqueFunction(function=_robot_nodes),
        bridge,
        ground_truth,
    ])
