"""Benchmark the fixed-noise baseline against the Mamba-adaptive ESEKF.

Replays each recording offline through both filters and reports position /
orientation error, per-disturbance error, recovery time, detection latency,
false alarms and inference cost. Recordings need ground truth.

    ros2 run mamba_ekf evaluate_localization data/eval/*.npz \\
        --model models/dynamics.pt -o results/
"""

import argparse
import json
import math
from pathlib import Path

from mamba_ekf.evaluation.metrics import MetricParams, compute_metrics, error_series
from mamba_ekf.evaluation.replay import replay
from mamba_ekf.monitor import MambaMonitor, MonitorParams
from mamba_ekf.recording import Recording


def fmt(x, digits=2):
    return '-' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{digits}f}'


def nan_to_none(x):
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [nan_to_none(v) for v in x]
    return None if isinstance(x, float) and math.isnan(x) else x


def print_tables(all_metrics: dict):
    print('\n' + '=' * 96)
    print(f'{"recording":<24}{"method":<10}{"RMSE[m]":>9}{"yaw[deg]":>10}{"max[m]":>9}'
          f'{"nominal[m]":>12}{"false alarm":>13}{"lat p95[ms]":>13}{"RT factor":>10}')
    print('-' * 96)
    for name, methods in all_metrics.items():
        for method, m in methods.items():
            print(f'{name[:23]:<24}{method:<10}{fmt(m.rmse_pos):>9}{fmt(m.rmse_yaw_deg):>10}'
                  f'{fmt(m.max_pos):>9}{fmt(m.nominal_rmse_pos):>12}'
                  f'{fmt(m.false_alarm_rate):>13}{fmt(m.latency_p95_ms):>13}'
                  f'{fmt(m.realtime_factor, 4):>10}')

    rows = [(name, method, e) for name, methods in all_metrics.items()
            for method, m in methods.items() for e in m.events]
    if rows:
        print('\n' + f'{"recording":<24}{"event":<18}{"method":<10}{"RMSE[m]":>9}'
              f'{"peak[m]":>9}{"recovery[s]":>13}{"detect[s]":>11}')
        print('-' * 94)
        for name, method, e in rows:
            print(f'{name[:23]:<24}{e.name[:17]:<18}{method:<10}{fmt(e.rmse_during):>9}'
                  f'{fmt(e.peak_error):>9}{fmt(e.recovery_time):>13}'
                  f'{fmt(e.detection_latency):>11}')
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recordings', nargs='+', help='.npz files from bag_to_npz')
    ap.add_argument('--model', help='Mamba checkpoint; omit to evaluate the baseline only')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--mode', default='window', choices=['window', 'stream'])
    ap.add_argument('--window', type=int, help="history length (default: model's training window)")
    ap.add_argument('--threshold', type=float, default=MonitorParams.threshold)
    ap.add_argument('--gain', type=float, default=MonitorParams.gain)
    ap.add_argument('--align', default='origin', choices=['origin', 'se2'])
    ap.add_argument('--init-from-gt', action='store_true',
                    help='initialise heading from ground truth (same for both methods)')
    ap.add_argument('--post-window', type=float, default=MetricParams.post_window)
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('-o', '--out', default='results')
    args = ap.parse_args()

    monitor = None
    if args.model:
        monitor = MambaMonitor(args.model, MonitorParams(
            window=args.window, mode=args.mode, threshold=args.threshold, gain=args.gain),
            device=args.device)
        print(f'adaptive: {monitor.backend} backend, {args.mode} mode on {monitor.device}')
    metric_params = MetricParams(align=args.align, post_window=args.post_window)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for path in args.recordings:
        rec = Recording.load(path)
        results = {'baseline': replay(rec, init_from_gt=args.init_from_gt)}
        if monitor is not None:
            results['adaptive'] = replay(rec, monitor, init_from_gt=args.init_from_gt)
        all_metrics[rec.name] = {m: compute_metrics(rec, r, metric_params)
                                 for m, r in results.items()}
        if not args.no_plots:
            from mamba_ekf.evaluation.plots import plot_run
            errors = {m: error_series(rec, r, args.align) for m, r in results.items()}
            plot_run(out / f'{rec.name}.png', rec, results, errors)

    print_tables(all_metrics)
    summary = {name: {m: v.to_dict() for m, v in methods.items()}
               for name, methods in all_metrics.items()}
    with open(out / 'metrics.json', 'w') as f:
        json.dump(nan_to_none(summary), f, indent=2)
    print(f'wrote {out / "metrics.json"}' + ('' if args.no_plots else ' and plots'))


if __name__ == '__main__':
    main()
