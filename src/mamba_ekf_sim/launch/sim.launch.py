import json
import os
import sys
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

from mamba_ekf_sim.base import MotorParams, motor_model_sdf, sample_motor
from mamba_ekf_sim.rosario_base import RosarioParams, rosario_model_sdf, sample_rosario
from mamba_ekf_sim.terrain.generate_world import height_at

BRIDGE_TOPICS = [
    '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
    '/gps/fix@sensor_msgs/msg/NavSatFix[gz.msgs.NavSat',
    '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
    '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
    '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
    '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
]
ODOM_BRIDGE = '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry'


def _robot_nodes(context):
    world = LaunchConfiguration('world').perform(context)
    params_json = os.path.splitext(world)[0] + '.json'
    x = float(LaunchConfiguration('x').perform(context))
    y = float(LaunchConfiguration('y').perform(context))
    z = LaunchConfiguration('z').perform(context)
    if not z:
        z = str(height_at(params_json, x, y) + 0.5)
    model_file = LaunchConfiguration('model_file').perform(context)
    base = LaunchConfiguration('base').perform(context)
    seed = int(LaunchConfiguration('seed').perform(context))
    bridge = list(BRIDGE_TOPICS)
    nodes = []
    if base == 'motor':
        # torque-limited wheel motors + encoder odometry (mamba_ekf_sim.base)
        randomize = LaunchConfiguration('randomize_motor').perform(context) == 'true'
        params = sample_motor(seed) if randomize else MotorParams()
        with open(model_file) as f:
            sdf = motor_model_sdf(f.read(), params)
        out_dir = tempfile.mkdtemp(prefix='mamba_ekf_motor_')
        model_file = os.path.join(out_dir, 'model.sdf')
        with open(model_file, 'w') as f:
            f.write(sdf)
        with open(os.path.join(out_dir, 'motor.json'), 'w') as f:
            json.dump({'seed': seed, **params.to_dict()}, f, indent=2)
        nodes.append(Node(package='mamba_ekf_sim', executable='base_driver', output='screen',
                          parameters=[{'use_sim_time': True, 'seed': seed,
                                       'randomize': randomize}]))
    elif base == 'rosario':
        # Rosario weed-removal robot: Ackermann, four hub motors, Rosario-style /odom
        # (mamba_ekf_sim.rosario_base); the robot SDF is generated, model_file unused
        randomize = LaunchConfiguration('randomize_motor').perform(context) == 'true'
        params = sample_rosario(seed) if randomize else RosarioParams()
        out_dir = tempfile.mkdtemp(prefix='mamba_ekf_rosario_')
        model_file = os.path.join(out_dir, 'model.sdf')
        with open(model_file, 'w') as f:
            f.write(rosario_model_sdf(params))
        with open(os.path.join(out_dir, 'rosario.json'), 'w') as f:
            json.dump({'seed': seed, **params.to_dict()}, f, indent=2)
        nodes.append(Node(package='mamba_ekf_sim', executable='rosario_driver', output='screen',
                          parameters=[{'use_sim_time': True, 'seed': seed,
                                       'randomize': randomize}]))
    elif base == 'ideal':
        bridge.append(ODOM_BRIDGE)          # Gazebo DiffDrive publishes the odometry
    else:
        raise ValueError(f"base must be 'ideal', 'motor' or 'rosario', got {base!r}")
    nodes.append(Node(package='ros_gz_bridge', executable='parameter_bridge',
                      arguments=bridge, output='screen'))
    nodes.append(Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', model_file,
            '-name', 'diff_bot',
            '-x', str(x), '-y', str(y), '-z', z,
        ],
        output='screen',
    ))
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
        DeclareLaunchArgument('base', default_value='ideal',
                              description='ideal: Gazebo DiffDrive (wheels follow the command '
                                          'exactly); motor: torque-limited wheel motors and '
                                          'encoder odometry (mamba_ekf_sim.base); rosario: '
                                          'the Rosario dataset robot (Ackermann, hub '
                                          'motors, dataset-style odometry; '
                                          'mamba_ekf_sim.rosario_base)'),
        DeclareLaunchArgument('seed', default_value='0',
                              description='seed for the per-run robot parameters (base:=motor|rosario)'),
        DeclareLaunchArgument('randomize_motor', default_value='true',
                              description='vary robot parameters per seed (base:=motor|rosario)'),
        DeclareLaunchArgument(
            'model_file',
            default_value=os.path.join(pkg_share, 'models', 'diff_bot', 'model.sdf'),
        ),
        gz_sim,
        OpaqueFunction(function=_robot_nodes),
        ground_truth,
    ])
