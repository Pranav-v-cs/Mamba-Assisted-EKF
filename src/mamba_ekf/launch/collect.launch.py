"""One data-collection run in a generated world (needs mamba_ekf_sim).

    ros2 run mamba_ekf_sim generate_world --seed 7 --output-dir worlds
    ros2 launch mamba_ekf collect.launch.py world:=$PWD/worlds/terrain_7.sdf \\
        seed:=7 duration:=300 bag_out:=bags/train/run_7
    ros2 run mamba_ekf bag_to_npz bags/train/run_7 -o data/train --world worlds/terrain_7.json

Starts the simulator (mamba_ekf_sim/sim.launch.py), drives the robot with seeded random commands and records the
raw sensor streams, commands and ground truth on simulation time. The launch shuts
down when the driver finishes. With ``scenario`` the disturbance injector also runs
and its /disturbed/* outputs and labels are recorded (convert with --prefix
/disturbed); scripts/collect.sh loops this over seeds.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

from mamba_ekf.launch_utils import resolve_scenario

RAW_TOPICS = ['/imu', '/odom', '/gps/fix', '/cmd_vel', '/ground_truth/pose', '/clock']
DISTURBED_PREFIX = '/disturbed'


def launch_setup(context):
    arg = context.launch_configurations
    share = Path(get_package_share_directory('mamba_ekf'))
    world = Path(arg['world']).resolve()
    if not world.is_file():
        raise FileNotFoundError(f'world not found: {world} (generate it with generate_world)')
    world_json = world.with_suffix('.json')

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory('mamba_ekf_sim'))
                                          / 'launch' / 'sim.launch.py')),
        launch_arguments={'world': str(world), 'x': arg['x'], 'y': arg['y'],
                          'headless': arg['headless'], 'base': arg['base'],
                          'seed': arg['seed']}.items())
    actions = [sim]

    drive = Node(package='mamba_ekf', executable='drive', output='screen',
                 parameters=[{'use_sim_time': True, 'seed': int(arg['seed']),
                              'duration': float(arg['duration']),
                              'profile': arg['drive_profile'],
                              'world_json': str(world_json) if world_json.is_file() else ''}])
    actions += [drive, RegisterEventHandler(OnProcessExit(target_action=drive,
                                                          on_exit=[Shutdown()]))]

    topics = list(RAW_TOPICS)
    if arg['scenario']:
        actions.append(Node(
            package='mamba_ekf', executable='disturbance_injector', output='screen',
            parameters=[{'scenario_file': resolve_scenario(share, arg['scenario']),
                         'output_prefix': DISTURBED_PREFIX, 'use_sim_time': True}]))
        topics += [DISTURBED_PREFIX + t for t in ('/imu', '/odom', '/gps/fix')]
        topics.append('/disturbance/active')

    if arg['bag_out']:
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '--use-sim-time', '-o', arg['bag_out'], *topics],
            output='screen'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', description='absolute path to a generated world SDF'),
        DeclareLaunchArgument('seed', default_value='0', description='driver seed'),
        DeclareLaunchArgument('duration', default_value='300.0',
                              description='simulated seconds of driving'),
        DeclareLaunchArgument('bag_out', default_value='', description='rosbag2 output directory'),
        DeclareLaunchArgument('scenario', default_value='',
                              description='disturbance scenario to inject online (optional)'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('headless', default_value='true', description='no Gazebo GUI'),
        DeclareLaunchArgument('base', default_value='ideal',
                              description='robot base: ideal (DiffDrive) | motor (torque-'
                                          'limited motors, encoder odometry) | rosario '
                                          '(Rosario dataset robot; use drive_profile:=rosario)'),
        DeclareLaunchArgument('drive_profile', default_value='nominal',
                              description='driving profile (nominal | aggressive | rosario)'),
        OpaqueFunction(function=launch_setup),
    ])
