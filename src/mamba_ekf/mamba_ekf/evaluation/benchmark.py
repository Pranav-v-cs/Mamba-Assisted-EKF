"""Measure per-tick Mamba monitor latency (window vs streaming inference).

Use on the target hardware (e.g. the Raspberry Pi) to check the model fits
the tick budget. Without --model a randomly initialised model of the given
size is benchmarked.

    ros2 run mamba_ekf benchmark_model --device cpu --window 100   # on the robot
    scripts/py.sh benchmark_model --device cuda                    # GPU, system Python
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from mamba_ekf.features import FEATURES, TARGETS
from mamba_ekf.models import MambaDynamics, save_checkpoint
from mamba_ekf.monitor import MambaMonitor, MonitorParams


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', help='checkpoint (default: random model)')
    ap.add_argument('--d-model', type=int, default=64)
    ap.add_argument('--n-layers', type=int, default=2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--window', type=int, help="history length (default: model's training window)")
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--warmup', type=int, default=10,
                    help='ticks excluded from stats (kernel JIT / caches)')
    ap.add_argument('--rate', type=float, default=20.0, help='target tick rate [Hz]')
    ap.add_argument('--threads', type=int, help='torch CPU threads')
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    with tempfile.TemporaryDirectory() as tmp:
        path = args.model
        if path is None:
            path = str(Path(tmp) / 'random.pt')
            model = MambaDynamics(len(FEATURES), len(TARGETS), d_model=args.d_model,
                                  n_layers=args.n_layers, backend='ref')
            save_checkpoint(path, model, np.zeros(len(FEATURES)), np.ones(len(FEATURES)),
                            np.ones(len(TARGETS)))

        budget_ms = 1e3 / args.rate
        print(f'device={args.device} threads={torch.get_num_threads()} '
              f'budget={budget_ms:.1f} ms/tick')
        rng = np.random.default_rng(0)
        for mode in ('window', 'stream'):
            monitor = MambaMonitor(path, MonitorParams(window=args.window, mode=mode),
                                   device=args.device)
            lat = []
            for _ in range(monitor.params.window + args.warmup + args.iters):
                out = monitor.push(rng.normal(size=len(FEATURES)))
                if out is not None:
                    lat.append(out.latency_s * 1e3)
            lat = np.asarray(lat[args.warmup:])
            print(f'  {mode:<7} ({monitor.backend:<4}, L={monitor.params.window}) mean {lat.mean():7.2f} ms  '
                  f'p95 {np.percentile(lat, 95):7.2f} ms  max {lat.max():7.2f} ms  '
                  f'-> {"OK" if np.percentile(lat, 95) < budget_ms else "TOO SLOW"}')


if __name__ == '__main__':
    main()
