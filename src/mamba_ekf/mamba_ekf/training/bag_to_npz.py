"""Convert rosbag2 recordings into fixed-rate feature arrays for training.

Uses bag receive timestamps for every topic, mirroring how mamba_node
zero-order-holds the latest message on its timer.

    ros2 run mamba_ekf bag_to_npz bags/run1 bags/run2 -o data/ --rate 20
"""

import argparse
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from mamba_ekf.features import FEATURES, zoh_resample


def extract(msg_type: str, msg) -> dict[str, float]:
    if msg_type == 'imu':
        return {'imu_ax': msg.linear_acceleration.x, 'imu_wz': msg.angular_velocity.z}
    if msg_type == 'wheel':
        return {'wheel_v': msg.twist.twist.linear.x, 'wheel_w': msg.twist.twist.angular.z}
    return {'cmd_v': msg.linear.x, 'cmd_w': msg.angular.z}


def read_bag(path: str, topics: dict[str, str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    type_names = {t.name: t.type for t in reader.get_all_topics_and_types()}
    for role, topic in topics.items():
        if topic not in type_names:
            raise SystemExit(f'{path}: topic {topic} ({role}) not in bag')
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics.values())))
    role_of = {topic: role for role, topic in topics.items()}
    msg_cls = {topic: get_message(type_names[topic]) for topic in topics.values()}

    samples = {f: ([], []) for f in FEATURES}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        values = extract(role_of[topic], deserialize_message(data, msg_cls[topic]))
        for name, value in values.items():
            samples[name][0].append(t_ns * 1e-9)
            samples[name][1].append(value)
    return {f: (np.asarray(t), np.asarray(v)) for f, (t, v) in samples.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+', help='rosbag2 directories')
    ap.add_argument('-o', '--out', default='data', help='output directory')
    ap.add_argument('--rate', type=float, default=20.0, help='sampling rate [Hz]')
    ap.add_argument('--imu-topic', default='/imu/data')
    ap.add_argument('--wheel-topic', default='/wheel/odom')
    ap.add_argument('--cmd-topic', default='/cmd_vel')
    args = ap.parse_args()

    topics = {'imu': args.imu_topic, 'wheel': args.wheel_topic, 'cmd': args.cmd_topic}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for bag in args.bags:
        times, feats = zoh_resample(read_bag(bag, topics), args.rate)
        dest = out / f'{Path(bag).resolve().name}.npz'
        np.savez_compressed(dest, times=times, features=feats,
                            feature_names=np.array(FEATURES), rate_hz=args.rate)
        print(f'{bag}: {len(times)} samples -> {dest}')


if __name__ == '__main__':
    main()
