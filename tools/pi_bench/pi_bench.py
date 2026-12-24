#!/usr/bin/env python3
"""Per-tick latency of the learned detectors on a Raspberry Pi (or any CPU).

Standalone: needs only numpy + torch (CPU) and the bundled mamba_ekf model code (no
ROS, no mamba_ssm; Mamba runs on its pure-PyTorch reference backend). Built by
``scripts/py.sh pi_bundle <results> -o bundle.tar.gz``; see README.md.

    python3 pi_bench.py -o pi_bench.json                 # full run (~10-18 min on a Pi 3)
    python3 pi_bench.py --quick -o /tmp/pi_quick.json    # smoke test (seconds)

Measures, through the same MambaMonitor the live node uses (normalisation, model,
mismatch detector):
  * every bundled checkpoint in window mode (re-run the history window each tick) and
    stream mode (one recurrent step per tick, where the architecture supports it):
    mean / p50 / p95 / p99 / max per-tick latency after warm-up, and RSS;
  * a latency-vs-window-length sweep with randomly initialised models of each
    architecture (same sizes as the checkpoints) at L in --windows, both modes;
both with one torch thread and with all cores. A background sampler records the CPU
frequency over time, plus SoC temperature and ``vcgencmd get_throttled`` when
available. Everything goes into one JSON file.

Runtime is capped: each case gets at most --max-seconds of measurement, shrunk
automatically so the whole run stays within --budget-min minutes.
"""

import argparse
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# bundle layout: ./mamba_ekf next to this script; source tree: <repo>/src/mamba_ekf
for _root in (HERE, HERE.parents[1] / 'src' / 'mamba_ekf'):
    if (_root / 'mamba_ekf' / 'models').is_dir():
        sys.path.insert(0, str(_root))
        break

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mamba_ekf.features import FEATURES, TASKS  # noqa: E402
from mamba_ekf.models import ARCHS, build_model, count_parameters, save_checkpoint  # noqa: E402
from mamba_ekf.monitor import MambaMonitor, MonitorParams  # noqa: E402

TASK = TASKS['consistency']
# architecture sizes for the sweep when no checkpoint of that architecture is bundled
# (mirrors experiments/paper.yaml)
DEFAULT_SIZES = {
    'mamba': {'d_model': 64, 'n_layers': 2, 'd_state': 16},
    'gru': {'d_model': 64, 'n_layers': 2}, 'lstm': {'d_model': 64, 'n_layers': 2},
    'transformer': {'d_model': 64, 'n_layers': 2, 'n_heads': 4},
    'tcn': {'d_model': 64, 'n_layers': 6}, 'mlp': {'d_model': 128, 'n_layers': 2, 'lookback': 10},
    'linear': {'lags': 20},
}
STREAMING = {'mamba', 'gru', 'lstm', 'linear'}
TICK_BUDGET_MS = 50.0          # 20 Hz feature rate


# ------------------------------------------------------------------ system probes
def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def rss_mb() -> dict:
    """Current and peak (high-water mark) resident set size of this process [MB]."""
    out = {}
    status = _read('/proc/self/status') or ''
    for line in status.splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:')):
            out['rss_mb' if line.startswith('VmRSS') else 'peak_rss_mb'] = \
                int(line.split()[1]) / 1024
    if 'peak_rss_mb' not in out:            # non-Linux: ru_maxrss (KB on Linux, B on macOS)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out['peak_rss_mb'] = peak / (1024 if sys.platform != 'darwin' else 1024 ** 2)
    return out


def cpu_freqs_mhz() -> list:
    freqs = []
    for cpu in sorted(Path('/sys/devices/system/cpu').glob('cpu[0-9]*')):
        v = _read(cpu / 'cpufreq' / 'scaling_cur_freq')
        if v is not None:
            freqs.append(int(v) / 1000)
    return freqs


def vcgencmd(*args):
    exe = shutil.which('vcgencmd')
    if exe is None:
        return None
    try:
        return subprocess.run([exe, *args], capture_output=True, text=True,
                              timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def temperature_c():
    out = vcgencmd('measure_temp')                     # "temp=48.3'C"
    if out and '=' in out:
        try:
            return float(out.split('=')[1].split("'")[0])
        except ValueError:
            pass
    v = _read('/sys/class/thermal/thermal_zone0/temp')
    return int(v) / 1000 if v else None


class Sampler(threading.Thread):
    """Samples CPU frequency every ``period`` s; temperature / throttling every 5th."""

    def __init__(self, period=1.0):
        super().__init__(daemon=True)
        self.period, self.t0 = period, time.time()
        self.freq, self.temp, self.throttled = [], [], []
        self.stop = threading.Event()

    def sample(self, slow=True):
        t = round(time.time() - self.t0, 2)
        f = cpu_freqs_mhz()
        if f:
            self.freq.append({'t': t, 'mhz': f})
        if slow:
            c = temperature_c()
            if c is not None:
                self.temp.append({'t': t, 'celsius': c})
            th = vcgencmd('get_throttled')             # "throttled=0x0"
            if th:
                self.throttled.append({'t': t, 'value': th.split('=')[-1]})

    def run(self):
        k = 0
        while not self.stop.wait(self.period):
            k += 1
            self.sample(slow=k % 5 == 0)


# ------------------------------------------------------------------- measurement
class Budget:
    """Shrinks the per-case measurement time so the whole run fits ``minutes``."""

    def __init__(self, minutes, max_seconds, n_cases):
        self.deadline = time.perf_counter() + 60 * minutes
        self.max_seconds, self.left = max_seconds, n_cases

    def next(self) -> float:
        remaining = max(0.0, self.deadline - time.perf_counter())
        share = remaining / max(self.left, 1) * 0.8   # keep 20% for loading / filling
        self.left -= 1
        return max(0.05, min(self.max_seconds, share))


def measure(ckpt, mode, window, threads, args, seconds, rng) -> dict:
    torch.set_num_threads(threads)
    try:
        mon = MambaMonitor(str(ckpt), MonitorParams(mode=mode, window=window), device='cpu')
    except ValueError as e:                               # window-only architecture
        return {'skipped': str(e)}
    feats = rng.normal(size=(mon.params.window + 1, len(FEATURES))).astype(np.float32)
    start = time.perf_counter()
    i = 0
    while mon.push(feats[i % len(feats)]) is None:      # fill the history
        i += 1
    fill_s = time.perf_counter() - start
    lat = []
    start = time.perf_counter()
    k = 0
    while True:
        out = mon.push(feats[(i + k) % len(feats)])
        k += 1
        if k > args.warmup:
            lat.append(out.latency_s * 1e3)
        elapsed = time.perf_counter() - start
        if len(lat) >= args.iters or (elapsed > seconds and len(lat) >= args.min_iters):
            break
        if len(lat) >= 1 and elapsed > 4 * seconds:     # hard stop for very slow cases
            break
    lat = np.asarray(lat)
    return {'n': int(len(lat)), 'mean_ms': float(lat.mean()),
            'p50_ms': float(np.percentile(lat, 50)), 'p95_ms': float(np.percentile(lat, 95)),
            'p99_ms': float(np.percentile(lat, 99)), 'max_ms': float(lat.max()),
            'std_ms': float(lat.std()), 'fill_s': round(fill_s, 3),
            'params': count_parameters(mon.model), 'window': mon.params.window,
            'backend': mon.backend, **rss_mb()}


def random_checkpoint(arch, config, window, path) -> Path:
    """Randomly initialised model of ``arch`` with the deployed layout (consistency
    task, one sub-network per head) saved as a checkpoint the monitor can load."""
    if config is None:
        heads = [{'n_out': len(h.targets), 'input_mask': m}
                 for h, m in zip(TASK.heads, TASK.head_masks())]
        config = {'n_in': len(FEATURES), 'n_out': len(TASK.targets), 'heads': heads,
                  **DEFAULT_SIZES.get(arch, {})}
    torch.manual_seed(0)
    model = build_model(arch, backend='ref', **config)
    save_checkpoint(path, model, np.zeros(len(FEATURES)), np.ones(len(FEATURES)),
                    np.ones(len(TASK.targets)),
                    extra={'window': window, 'rate_hz': 20.0, 'task': TASK.name,
                           'targets': list(TASK.targets), 'horizon': TASK.horizon})
    return path


def system_info() -> dict:
    return {'hostname': platform.node(), 'platform': platform.platform(),
            'machine': platform.machine(), 'python': platform.python_version(),
            'torch': torch.__version__, 'numpy': np.__version__, 'cpus': os.cpu_count(),
            'model': (_read('/proc/device-tree/model') or '').rstrip('\x00') or None,
            'torch_threads_default': torch.get_num_threads(),
            'vcgencmd': shutil.which('vcgencmd') is not None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-o', '--out', default='pi_bench.json')
    ap.add_argument('--checkpoints', default=str(HERE / 'checkpoints'),
                    help='directory of .pt checkpoints (default: ./checkpoints)')
    ap.add_argument('--windows', type=int, nargs='+', default=[25, 50, 100, 200, 400])
    ap.add_argument('--archs', nargs='+', help='sweep these architectures (default: those '
                    'of the checkpoints, or all)')
    ap.add_argument('--threads', nargs='+', default=['1', 'all'],
                    help="torch thread counts; 'all' = every core")
    ap.add_argument('--iters', type=int, default=200, help='max measured ticks per case')
    ap.add_argument('--min-iters', type=int, default=5)
    ap.add_argument('--warmup', type=int, default=3, help='ticks excluded from the stats')
    ap.add_argument('--max-seconds', type=float, default=4.0,
                    help='measurement time per case (upper bound)')
    ap.add_argument('--budget-min', type=float, default=18.0,
                    help='target total runtime; per-case time shrinks to fit')
    ap.add_argument('--sample-period', type=float, default=1.0, help='CPU frequency [s]')
    ap.add_argument('--no-sweep', action='store_true')
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: 2 windows, few ticks, short budget')
    args = ap.parse_args(argv)
    if args.quick:
        args.windows, args.iters, args.min_iters, args.warmup = args.windows[:2], 5, 2, 1
        args.max_seconds, args.budget_min = 0.2, 2.0

    ckpts = sorted(Path(args.checkpoints).glob('*.pt')) if Path(args.checkpoints).is_dir() \
        else []
    cores = os.cpu_count() or 1
    threads = sorted({cores if t == 'all' else int(t) for t in args.threads})
    infos = []
    for p in ckpts:
        c = torch.load(p, map_location='cpu', weights_only=False)
        infos.append({'name': p.stem, 'file': p.name, 'arch': c.get('arch', 'mamba'),
                      'config': c['config'], 'window': int(c.get('window', 100))})
    archs = args.archs or list(dict.fromkeys(i['arch'] for i in infos)) or sorted(ARCHS)
    unknown = set(archs) - set(ARCHS)
    if unknown:
        raise SystemExit(f'unknown architectures {sorted(unknown)}; expected {sorted(ARCHS)}')
    config_of = {}
    for i in infos:
        config_of.setdefault(i['arch'], i['config'])

    def modes(arch):
        return ['window', 'stream'] if arch in STREAMING else ['window']

    n_cases = (sum(len(modes(i['arch'])) for i in infos)
               + (0 if args.no_sweep else
                  sum(len(modes(a)) for a in archs) * len(args.windows))) * len(threads)
    print(f'{system_info()["model"] or platform.machine()}: {len(infos)} checkpoints, '
          f'sweep {"off" if args.no_sweep else f"{archs} x L={args.windows}"}, threads '
          f'{threads}: {n_cases} cases, <= {args.max_seconds:.1f} s measurement each; '
          f'estimated {min(args.budget_min, n_cases * (args.max_seconds + 1) / 60):.0f} min '
          f'(capped at ~{args.budget_min:.0f})', flush=True)

    sampler = Sampler(args.sample_period)
    sampler.sample()
    sampler.start()
    budget = Budget(args.budget_min, args.max_seconds, n_cases)
    rng = np.random.default_rng(0)
    result = {'system': system_info(), 'args': vars(args), 'started': time.time(),
              'tick_budget_ms': TICK_BUDGET_MS, 'baseline': rss_mb(),
              'checkpoints': [], 'sweep': []}
    t_start = time.perf_counter()

    def report(row):
        if 'skipped' in row:
            return
        print(f"  {row.get('name', row['arch']):<14} L={row['window']:<4} {row['mode']:<6} "
              f"{row['threads']}t  mean {row['mean_ms']:8.2f}  p95 {row['p95_ms']:8.2f}  "
              f"p99 {row['p99_ms']:8.2f} ms  (n={row['n']}, rss {row.get('rss_mb', 0):.0f} MB)",
              flush=True)

    try:
        for info in infos:
            for mode in modes(info['arch']):
                for th in threads:
                    row = {'name': info['name'], 'file': info['file'], 'arch': info['arch'],
                           'mode': mode, 'threads': th,
                           **measure(Path(args.checkpoints) / info['file'], mode, None, th,
                                     args, budget.next(), rng)}
                    row.setdefault('window', info['window'])
                    result['checkpoints'].append(row)
                    report(row)
        if not args.no_sweep:
            with tempfile.TemporaryDirectory() as tmp:
                for arch in archs:
                    for L in args.windows:
                        path = random_checkpoint(arch, config_of.get(arch), L,
                                                 Path(tmp) / f'{arch}_{L}.pt')
                        for mode in modes(arch):
                            for th in threads:
                                row = {'arch': arch, 'mode': mode, 'threads': th,
                                       **measure(path, mode, L, th, args, budget.next(), rng)}
                                row.setdefault('window', L)
                                result['sweep'].append(row)
                                report(row)
    finally:
        sampler.stop.set()
        sampler.join(timeout=5)
        sampler.sample()
        result.update(finished=time.time(), duration_s=time.perf_counter() - t_start,
                      cpu_freq=sampler.freq, temperature=sampler.temp,
                      throttled=sampler.throttled, final=rss_mb())
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f'wrote {args.out} ({result["duration_s"] / 60:.1f} min)')
        bad = [s['value'] for s in sampler.throttled if s['value'] not in ('0x0', '0')]
        if bad:
            print(f'WARNING: throttling/under-voltage flags seen: {sorted(set(bad))} '
                  '(results may be pessimistic; check the power supply and cooling)')
    return result


if __name__ == '__main__':
    main()
