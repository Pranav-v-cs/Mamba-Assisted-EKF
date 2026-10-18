"""Adaptive localization: ESEKF + Mamba mismatch detector.

    ros2 launch mamba_ekf localization.launch.py model_path:=models/dynamics.pt
    ros2 launch mamba_ekf localization.launch.py use_mamba:=false   # fixed-noise baseline
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_params = str(Path(get_package_share_directory('mamba_ekf'))
                         / 'config' / 'localization.yaml')
    params = LaunchConfiguration('params_file')
    use_mamba = LaunchConfiguration('use_mamba')
    use_sim_time = LaunchConfiguration('use_sim_time')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('use_mamba', default_value='true',
                              description='false runs the fixed-noise ESEKF baseline'),
        DeclareLaunchArgument('model_path', default_value='',
                              description='Mamba dynamics checkpoint (.pt)'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),

        Node(package='mamba_ekf', executable='esekf_node', output='screen',
             parameters=[params, {'use_adaptive': use_mamba, 'use_sim_time': use_sim_time}]),
        Node(package='mamba_ekf', executable='mamba_node', output='screen',
             condition=IfCondition(use_mamba),
             parameters=[params, {'model_path': LaunchConfiguration('model_path'),
                                  'use_sim_time': use_sim_time}]),
    ])
