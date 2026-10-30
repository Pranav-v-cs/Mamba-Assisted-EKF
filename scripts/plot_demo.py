"""Figure of a recorded demo run (demo.launch.py bag_out:=...).

    pixi run -e cuda python scripts/plot_demo.py bags/demo/run -o results/demo/run.png

Top-down paths (ground truth, fixed ESEKF, Mamba-AESEKF), position error over time
with the injected disturbances shaded, and the noise scales Mamba applied.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ESTIMATORS = {'baseline': ('ESEKF (fixed noise)', '#e64b32'),
              'adaptive': ('Mamba-AESEKF', '#3282ff')}


def read(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path)), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    out = {}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        out.setdefault(topic, []).append((stamp * 1e-9, deserialize_message(
            data, get_message(types[topic]))))
    return out


def xy(msgs, get):
    return np.array([t for t, _ in msgs]), np.array([get(m) for _, m in msgs])


def intervals(label_msgs):
    """(name, start, end) of each disturbance from /disturbance/active."""
    open_, spans = {}, []
    for t, m in label_msgs:
        for name in m.active:
            open_.setdefault(name, t)
        for name in [n for n in open_ if n not in m.active]:
            spans.append((name, open_.pop(name), t))
    end = label_msgs[-1][0] if label_msgs else 0.0
    spans += [(n, s, end) for n, s in open_.items()]
    return spans


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag')
    ap.add_argument('-o', '--out', default='results/demo/demo.png')
    args = ap.parse_args()
    d = read(args.bag)

    gt_t, gt = xy(d['/ground_truth/pose'], lambda m: (m.pose.position.x, m.pose.position.y))
    t0 = gt_t[0]
    spans = intervals(d.get('/disturbance/active', []))
    fig = plt.figure(figsize=(13, 6.5))
    ax_xy = fig.add_subplot(1, 2, 1)
    ax_err = fig.add_subplot(2, 2, 2)
    ax_scale = fig.add_subplot(2, 2, 4, sharex=ax_err)

    ax_xy.plot(gt[:, 0], gt[:, 1], color='#3cb450', lw=2.5, label='ground truth')
    summary = []
    for key, (label, color) in ESTIMATORS.items():
        est_t, est = xy(d[f'/{key}/odometry/filtered'],
                        lambda m: (m.pose.pose.position.x, m.pose.pose.position.y))
        ax_xy.plot(est[:, 0], est[:, 1], color=color, lw=1.4, label=label)
        g = np.column_stack([np.interp(est_t, gt_t, gt[:, i]) for i in range(2)])
        err = np.hypot(*(est - g).T)
        rmse = np.sqrt(np.mean(err ** 2))
        summary.append(f'{label}: RMSE {rmse:.2f} m, max {err.max():.2f} m')
        ax_err.plot(est_t - t0, err, color=color, lw=1.2, label=f'{label} (RMSE {rmse:.2f} m)')
    ax_xy.plot(*gt[0], 'ko', ms=5)
    ax_xy.set(xlabel='east [m]', ylabel='north [m]', title='Paths')
    ax_xy.set_aspect('equal', adjustable='datalim')
    ax_xy.legend(loc='best', fontsize=9)
    ax_xy.grid(alpha=0.3)

    for ax in (ax_err, ax_scale):
        for _, s, e in spans:
            ax.axvspan(s - t0, e - t0, color='0.85', zorder=0)
    rows = []                               # stack labels of overlapping events
    for name, s, e in sorted(spans, key=lambda x: x[1]):
        row = next((i for i, end in enumerate(rows) if end <= s), len(rows))
        rows[row:row + 1] = [e]
        ax_err.text((s + e) / 2 - t0, 1.01 + 0.07 * row, name, ha='center', va='bottom',
                    transform=ax_err.get_xaxis_transform(), fontsize=8)
    ax_err.set(ylabel='position error [m]')
    ax_err.legend(loc='upper left', fontsize=9)
    ax_err.grid(alpha=0.3)

    n_t, scales = xy(d.get('/mamba/adaptive_noise', []), lambda m: (m.q_scale, m.r_wheel_scale))
    if len(n_t):
        ax_scale.semilogy(n_t - t0, scales[:, 0], color='#8c50c8', lw=1.0, label='IMU Q scale')
        ax_scale.semilogy(n_t - t0, scales[:, 1], color='#e6a01e', lw=1.0, label='wheel R scale')
    ax_scale.set(xlabel='time [s]', ylabel='Mamba noise scale')
    ax_scale.legend(loc='upper left', fontsize=9)
    ax_scale.grid(alpha=0.3, which='both')

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print('\n'.join(summary))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
