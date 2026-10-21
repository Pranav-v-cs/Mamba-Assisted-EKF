"""Adaptive localization: ESEKF + Mamba mismatch detector.

    ros2 launch mamba_ekf localization.launch.py model_path:=models/dynamics.pt
    ros2 launch mamba_ekf localization.launch.py use_mamba:=false   # fixed-noise baseline

Experiments: inject a disturbance scenario and record everything evaluation needs

    ros2 launch mamba_ekf localization.launch.py model_path:=models/dynamics.pt \\
        scenario:=wheel_slip bag_out:=bags/slip_run1

``scenario`` is a file in config/scenarios (without .yaml) or a path. When set,
the estimator listens to the injector's /disturbed/* topics.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch_ros.actions import Node

from mamba_ekf.launch_utils import resolve_scenario

SENSOR_TOPICS = {'imu_topic': '/imu', 'wheel_odom_topic': '/odom',
                 'gps_topic': '/gps/fix'}
DISTURBED_PREFIX = '/disturbed'


def launch_setup(context):
    share = Path(get_package_share_directory('mamba_ekf'))
    arg = context.launch_configurations
    use_mamba = arg['use_mamba'].lower() == 'true'
    use_sim_time = arg['use_sim_time'].lower() == 'true'
    scenario = resolve_scenario(share, arg['scenario'])
    params = arg['params_file']

    sensor_topics = dict(SENSOR_TOPICS)
    actions = []
    if scenario:
        sensor_topics = {k: DISTURBED_PREFIX + v for k, v in SENSOR_TOPICS.items()}
        actions.append(Node(
            package='mamba_ekf', executable='disturbance_injector', output='screen',
            parameters=[params, {'scenario_file': scenario, 'output_prefix': DISTURBED_PREFIX,
                                 'use_sim_time': use_sim_time, **SENSOR_TOPICS}]))

    actions.append(Node(
        package='mamba_ekf', executable='esekf_node', output='screen',
        parameters=[params, {'use_adaptive': use_mamba, 'use_sim_time': use_sim_time,
                             **sensor_topics}]))
    if use_mamba:
        mamba_topics = {k: v for k, v in sensor_topics.items() if k != 'gps_topic'}
        actions.append(Node(
            package='mamba_ekf', executable='mamba_node', output='screen',
            parameters=[params, {'model_path': arg['model_path'], 'mode': arg['mode'],
                                 'use_sim_time': use_sim_time, **mamba_topics}]))

    if arg['bag_out']:
        topics = sorted({*SENSOR_TOPICS.values(), *sensor_topics.values(), '/cmd_vel',
                         arg['gt_topic'], '/odometry/filtered', '/mamba/adaptive_noise',
                         '/disturbance/active', '/tf', '/tf_static'})
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-o', arg['bag_out'], *topics]
            + (['--use-sim-time'] if use_sim_time else []),
            output='screen'))
    return actions


def generate_launch_description():
    default_params = str(Path(get_package_share_directory('mamba_ekf'))
                         / 'config' / 'localization.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_mamba', default_value='true',
                              description='false runs the fixed-noise ESEKF baseline'),
        DeclareLaunchArgument('model_path', default_value='',
                              description='Mamba dynamics checkpoint (.pt)'),
        DeclareLaunchArgument('mode', default_value='window',
                              description='Mamba inference: window | stream'),
        DeclareLaunchArgument('scenario', default_value='',
                              description='disturbance scenario name or YAML path'),
        DeclareLaunchArgument('bag_out', default_value='',
                              description='record a rosbag for offline evaluation'),
        DeclareLaunchArgument('gt_topic', default_value='/ground_truth/pose'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        OpaqueFunction(function=launch_setup),
    ])
