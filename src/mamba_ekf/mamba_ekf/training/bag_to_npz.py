"""Convert rosbag2 recordings into Recording .npz files.

Each output holds the raw sensor streams, optional ground truth and
disturbance labels (for evaluation), and fixed-rate model features (for
training). Bag receive timestamps are used for every topic, mirroring how
mamba_node zero-order-holds the latest message on its timer.

    ros2 run mamba_ekf bag_to_npz bags/run1 bags/run2 -o data/ --rate 20

For disturbed runs, point the sensor topics at the injector outputs:

    ros2 run mamba_ekf bag_to_npz bags/slip -o data/ --prefix /disturbed

Runs in a generated world with slip zones: pass the world's JSON so time spent on a
zone (from ground truth) is labelled as wheel_slip

    ros2 run mamba_ekf bag_to_npz bags/run1 -o data/ --world worlds/terrain_1.json

IMU readings are reduced to (yaw rate, gravity-compensated forward acceleration)
with mamba_ekf.imu, the same as the nodes do at runtime.
"""

import argparse
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from mamba_ekf.imu import planar_imu_msg
from mamba_ekf.recording import LABEL_SEP, Recording
from mamba_ekf.world import label_slip_zones, load_world, world_datum


def yaw_from_quaternion(q) -> float:
    return float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2)))


def gt_pose(msg):
    pose = msg.pose.pose if hasattr(msg.pose, 'pose') else msg.pose   # Odometry | PoseStamped
    return [pose.position.x, pose.position.y, yaw_from_quaternion(pose.orientation)]


def gps_cov(msg):
    if msg.position_covariance_type == msg.COVARIANCE_TYPE_UNKNOWN:
        return np.full((2, 2), np.nan)
    return np.asarray(msg.position_covariance).reshape(3, 3)[:2, :2]


EXTRACTORS = {
    'imu': lambda m, compensate=True: {'imu': list(planar_imu_msg(m, compensate))},
    'wheel': lambda m: {'wheel': [m.twist.twist.linear.x, m.twist.twist.angular.z]},
    'gps': lambda m: {'gps': [m.latitude, m.longitude], 'gps_cov': gps_cov(m),
                      'gps_status': m.status.status},
    'cmd': lambda m: {'cmd': [m.linear.x, m.angular.z]},
    'gt': lambda m: {'gt': gt_pose(m)},
    'label': lambda m: {'labels': LABEL_SEP.join(m.active),
                        'label_types': LABEL_SEP.join(m.types)},
}
TIME_FIELD = {'imu': 'imu_t', 'wheel': 'wheel_t', 'gps': 'gps_t', 'cmd': 'cmd_t',
              'gt': 'gt_t', 'label': 'label_t'}


def read_bag(path: str, topics: dict[str, str], optional=('gt', 'label'),
             gravity_compensation: bool = True) -> Recording:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    type_names = {t.name: t.type for t in reader.get_all_topics_and_types()}
    present = {}
    for role, topic in topics.items():
        if topic in type_names:
            present[role] = topic
        elif role in optional:
            print(f'{path}: optional topic {topic} ({role}) not in bag, skipping')
        elif topic:
            raise SystemExit(f'{path}: topic {topic} ({role}) not in bag')
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(present.values())))
    role_of = {topic: role for role, topic in present.items()}
    msg_cls = {topic: get_message(type_names[topic]) for topic in present.values()}

    columns: dict[str, list] = {}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        role = role_of[topic]
        columns.setdefault(TIME_FIELD[role], []).append(t_ns * 1e-9)
        msg = deserialize_message(data, msg_cls[topic])
        values = (EXTRACTORS[role](msg, gravity_compensation) if role == 'imu'
                  else EXTRACTORS[role](msg))
        for key, value in values.items():
            columns.setdefault(key, []).append(value)

    arrays = {k: np.asarray(v) for k, v in columns.items()}
    return Recording(**arrays, name=Path(path).resolve().name)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+', help='rosbag2 directories')
    ap.add_argument('-o', '--out', default='data', help='output directory')
    ap.add_argument('--rate', type=float, default=20.0, help='feature sampling rate [Hz]')
    ap.add_argument('--prefix', default='',
                    help='prefix for the sensor topics, e.g. /disturbed')
    ap.add_argument('--imu-topic', default='/imu')
    ap.add_argument('--wheel-topic', default='/odom')
    ap.add_argument('--gps-topic', default='/gps/fix')
    ap.add_argument('--cmd-topic', default='/cmd_vel')
    ap.add_argument('--gt-topic', default='/ground_truth/pose',
                    help='nav_msgs/Odometry or geometry_msgs/PoseStamped')
    ap.add_argument('--labels-topic', default='/disturbance/active')
    ap.add_argument('--world', help='generated world JSON: label its slip zones from ground truth')
    ap.add_argument('--zone-margin', type=float, default=0.2,
                    help='grow slip zones by this much [m] (robot footprint)')
    ap.add_argument('--no-gravity-compensation', action='store_true',
                    help='keep raw gyro z / accel x (only for flat worlds)')
    ap.add_argument('--max-gap', type=float, default=1.0,
                    help='reject a bag whose IMU or ground truth has a gap longer than this '
                         '[s] (lost messages); 0 disables')
    args = ap.parse_args()

    p = args.prefix.rstrip('/')
    topics = {'imu': p + args.imu_topic, 'wheel': p + args.wheel_topic,
              'gps': p + args.gps_topic, 'cmd': args.cmd_topic,
              'gt': args.gt_topic, 'label': args.labels_topic}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for bag in args.bags:
        rec = read_bag(bag, topics, gravity_compensation=not args.no_gravity_compensation)
        # injected dropouts only hit wheel and GPS, so IMU / GT gaps mean lost messages
        for name, t in (('imu', rec.imu_t), ('ground truth', rec.gt_t)):
            gap = np.diff(t).max(initial=0.0)
            if args.max_gap > 0 and gap > args.max_gap:
                raise SystemExit(f'{bag}: {name} has a {gap:.1f} s gap (lost messages); '
                                 f'not converted (--max-gap {args.max_gap})')
        if args.world:
            if not len(rec.gt_t):
                raise SystemExit(f'{bag}: --world needs ground truth ({args.gt_topic})')
            world = load_world(args.world)
            visited = label_slip_zones(rec, world, args.zone_margin)
            rec.gps_datum = world_datum(world)    # GT-frame origin, for exact evaluation
            print(f'{bag}: robot crossed {visited} slip zone(s)')
        dest = out / f'{rec.name}.npz'
        rec.save(dest, rate_hz=args.rate)
        print(f'{bag}: {len(rec.imu_t)} imu, {len(rec.wheel_t)} wheel, {len(rec.gps_t)} gps, '
              f'{len(rec.gt_t)} gt, {len(rec.label_intervals())} disturbances -> {dest}')


if __name__ == '__main__':
    main()
