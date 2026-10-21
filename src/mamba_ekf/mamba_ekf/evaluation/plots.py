"""Per-recording comparison figure: trajectory, error over time, noise scales."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {'ground truth': '#222222', 'baseline': '#d1495b', 'adaptive': '#2e86ab'}


def plot_run(path, rec, results: dict, errors: dict):
    """``results`` / ``errors`` map method name -> ReplayResult / ErrorSeries."""
    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.4])
    ax_traj = fig.add_subplot(grid[:, 0])
    ax_err = fig.add_subplot(grid[0, 1])
    ax_yaw = fig.add_subplot(grid[1, 1], sharex=ax_err)
    ax_scale = fig.add_subplot(grid[2, 1], sharex=ax_err)

    first = next(iter(errors.values()))
    ax_traj.plot(*first.gt_xy.T, color=COLORS['ground truth'], lw=2, label='ground truth')
    t0 = first.t[0]
    for method, es in errors.items():
        color = COLORS.get(method)
        ax_traj.plot(*es.est_xy.T, color=color, lw=1.2, label=method)
        ax_err.plot(es.t - t0, es.pos, color=color, lw=1, label=method)
        ax_yaw.plot(es.t - t0, abs(es.yaw) * 57.2958, color=color, lw=1)

    for method, res in results.items():
        if len(res.tick_t):
            ax_scale.semilogy(res.tick_t - t0, res.scales[:, 0], lw=1, label='Q (IMU)')
            ax_scale.semilogy(res.tick_t - t0, res.scales[:, 1], lw=1, label='R wheel')

    for name, start, end in rec.label_intervals():
        for ax in (ax_err, ax_yaw, ax_scale):
            ax.axvspan(start - t0, end - t0, color='#f4a259', alpha=0.25, lw=0)
        ax_err.text((start + end) / 2 - t0, ax_err.get_ylim()[1], name, ha='center',
                    va='top', fontsize=7, rotation=90)

    ax_traj.set(title=rec.name, xlabel='x [m]', ylabel='y [m]', aspect='equal')
    ax_traj.legend(loc='best', fontsize=8)
    ax_err.set(ylabel='position error [m]')
    ax_err.legend(loc='upper left', fontsize=8)
    ax_yaw.set(ylabel='|yaw error| [deg]')
    ax_scale.set(ylabel='noise scale', xlabel='time [s]')
    if ax_scale.lines:
        ax_scale.legend(loc='upper left', fontsize=8)
    for ax in (ax_traj, ax_err, ax_yaw, ax_scale):
        ax.grid(alpha=0.3)
    fig.savefig(path, dpi=120)
    plt.close(fig)
