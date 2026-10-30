"""Live demo: fixed-noise ESEKF vs Mamba-adaptive ESEKF in Gazebo, side by side.

    ros2 run mamba_ekf_sim generate_world --seed 7 --output-dir worlds/demo
    ros2 launch mamba_ekf demo.launch.py world:=$PWD/worlds/demo/terrain_7.sdf \\
        model_path:=$PWD/models/dynamics.pt scenario:=wheel_slip

Starts the Gazebo server and, unless headless:=true, the Gazebo GUI as a separate
process (a GUI crash then leaves the run intact), drives the robot with seeded random
commands and injects ``scenario`` into the sensor streams. Both estimators get the
same disturbed /disturbed/* inputs; only the adaptive one listens to the Mamba
node. RViz shows the ground-truth path (green), the baseline (red) and the
adaptive estimate (blue), with live errors and noise scales above the robot. The
launch ends after ``duration`` seconds of simulation time; ``bag_out`` records the
run (convert with bag_to_npz --prefix /disturbed for evaluate_localization).
"""

import json
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, Shutdown, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

from mamba_ekf.launch_utils import resolve_scenario

SENSOR_TOPICS = {'imu_topic': '/imu', 'wheel_odom_topic': '/odom', 'gps_topic': '/gps/fix'}
DISTURBED_PREFIX = '/disturbed'


def node_params(params_file, node):
    return yaml.safe_load(Path(params_file).read_text())[node]['ros__parameters']


def launch_setup(context):
    arg = context.launch_configurations
    share = Path(get_package_share_directory('mamba_ekf'))
    world = Path(arg['world']).resolve()
    if not world.is_file():
        raise FileNotFoundError(f'world not found: {world} (generate it with generate_world)')
    world_json = world.with_suffix('.json')
    model = Path(arg['model_path']).resolve() if arg['model_path'] else None
    if model is None or not model.is_file():
        raise FileNotFoundError(f"model not found: {arg['model_path']!r} (train_dynamics)")
    scenario = resolve_scenario(share, arg['scenario'])
    params = arg['params_file']
    sim_time = {'use_sim_time': True}

    actions = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory('mamba_ekf_sim'))
                                          / 'launch' / 'sim.launch.py')),
        launch_arguments={'world': str(world), 'headless': 'true'}.items())]
    if arg['headless'].lower() != 'true':
        actions.append(ExecuteProcess(
            cmd=['gz', 'sim', '-g', '--render-engine-gui', arg['gui_render_engine']],
            output='log'))
        # camera follows the robot (gz-sim CameraTracking services); retried until the
        # GUI answers, then left alone so the view can still be changed by hand
        x, y, z = (float(v) for v in arg['follow_offset'].split(','))
        srv = 'gz service --reptype gz.msgs.Boolean --timeout 2000 -s'
        follow = (f"for i in $(seq 30); do "
                  f"{srv} /gui/follow --reqtype gz.msgs.StringMsg --req 'data: \"diff_bot\"' "
                  f"| grep -q true && {srv} /gui/follow/offset --reqtype gz.msgs.Vector3d "
                  f"--req 'x: {x}, y: {y}, z: {z}' && break; sleep 2; done")
        actions.append(TimerAction(period=3.0, actions=[
            ExecuteProcess(cmd=['bash', '-c', follow], output='log')]))

    drive = Node(package='mamba_ekf', executable='drive', output='screen',
                 parameters=[{**sim_time, 'seed': int(arg['seed']),
                              'duration': float(arg['duration']),
                              'world_json': str(world_json) if world_json.is_file() else ''}])
    actions += [drive, RegisterEventHandler(OnProcessExit(target_action=drive,
                                                          on_exit=[Shutdown()]))]

    # the injector is a pass-through without a scenario, so both paths look the same
    actions.append(Node(
        package='mamba_ekf', executable='disturbance_injector', output='screen',
        parameters=[node_params(params, 'disturbance_injector'),
                    {**sim_time, 'scenario_file': scenario, 'output_prefix': DISTURBED_PREFIX,
                     **SENSOR_TOPICS}]))
    disturbed = {k: DISTURBED_PREFIX + v for k, v in SENSOR_TOPICS.items()}

    esekf = node_params(params, 'esekf_node')
    datum = {}
    if world_json.is_file():           # estimates then live in the ground-truth frame
        meta = json.loads(world_json.read_text())
        datum = {'gps_origin_lat': float(meta['latitude_deg']),
                 'gps_origin_lon': float(meta['longitude_deg'])}
    for name, adaptive in (('baseline', False), ('adaptive', True)):
        actions.append(Node(
            package='mamba_ekf', executable='esekf_node', name=f'esekf_{name}', output='screen',
            parameters=[{**esekf, **sim_time, **disturbed, **datum, 'use_adaptive': adaptive,
                         'publish_tf': False,
                         'output_topic': f'/{name}/odometry/filtered'}]))
    actions.append(Node(
        package='mamba_ekf', executable='mamba_node', output='screen',
        parameters=[{**node_params(params, 'mamba_node'), **sim_time,
                     'model_path': str(model), 'mode': arg['mode'],
                     'imu_topic': disturbed['imu_topic'],
                     'wheel_odom_topic': disturbed['wheel_odom_topic']}]))

    actions.append(Node(package='mamba_ekf', executable='demo_compare', output='screen',
                        parameters=[{**sim_time, 'align_at_start': not datum}]))
    if arg['rviz'].lower() == 'true':
        # everything is drawn in the ground-truth frame; give RViz a TF frame named so
        actions.append(Node(package='tf2_ros', executable='static_transform_publisher',
                            arguments=['--frame-id', 'world', '--child-frame-id', 'odom'],
                            parameters=[sim_time]))
        actions.append(Node(package='rviz2', executable='rviz2', output='log',
                            arguments=['-d', str(share / 'config' / 'demo.rviz')],
                            parameters=[sim_time]))

    if arg['bag_out']:
        topics = [*SENSOR_TOPICS.values(), *disturbed.values(), '/cmd_vel', '/clock',
                  '/ground_truth/pose', '/disturbance/active', '/mamba/adaptive_noise',
                  '/baseline/odometry/filtered', '/adaptive/odometry/filtered',
                  '/demo/error/baseline', '/demo/error/adaptive']
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '--use-sim-time', '-o', arg['bag_out'], *topics],
            output='screen'))
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory('mamba_ekf'))
    return LaunchDescription([
        DeclareLaunchArgument('world', description='absolute path to a generated world SDF'),
        DeclareLaunchArgument('model_path', description='Mamba dynamics checkpoint (.pt)'),
        DeclareLaunchArgument('scenario', default_value='wheel_slip',
                              description='disturbance scenario name or YAML path ("" = none)'),
        DeclareLaunchArgument('seed', default_value='0', description='driver seed'),
        DeclareLaunchArgument('duration', default_value='150.0',
                              description='simulated seconds of driving'),
        DeclareLaunchArgument('mode', default_value='window', description='window | stream'),
        DeclareLaunchArgument('headless', default_value='false', description='no Gazebo GUI'),
        DeclareLaunchArgument('gui_render_engine', default_value='ogre',
                              description='Gazebo GUI renderer: ogre | ogre2'),
        DeclareLaunchArgument('follow_offset', default_value='-3.0,0.0,1.5',
                              description='Gazebo camera offset from the robot [m]'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('bag_out', default_value='', description='rosbag2 output directory'),
        DeclareLaunchArgument('params_file',
                              default_value=str(share / 'config' / 'localization.yaml')),
        OpaqueFunction(function=launch_setup),
    ])
