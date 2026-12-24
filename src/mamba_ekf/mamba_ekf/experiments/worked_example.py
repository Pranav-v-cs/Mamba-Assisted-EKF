"""Worked example: replay ONE evaluation episode and plot what each method did.

    scripts/py.sh worked_example results/paper_motor --recording eval_03 \
        --scenario wheel_slip --injection-seed 0 --methods fixed mamba

The episode is a clean evaluation recording with a scenario injected offline (default
wheel_slip), built exactly as the runner builds it; learned methods use the trained
checkpoints of the results directory (training seed --train-seed) and tuned settings
when the tune stage has run. Stacked panels over time: position error per method, the
learned methods' normalised mismatch per noise group (with their thresholds), and the
noise scales each adaptive method applied, with the disturbance intervals shaded.
Writes <results>/analysis/figures/worked_example_<recording>_<scenario>_s<seed>.{pdf,png}.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mamba_ekf.evaluation.metrics import MetricParams, error_series
from mamba_ekf.evaluation.replay import replay
from mamba_ekf.experiments import runner
from mamba_ekf.experiments.config import load_experiment, method_models

# validated categorical order (dataviz default palette), assigned to methods in order
SERIES = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2',
          '#ec4647')
SCALE_NAMES = ('q_scale', 'r_wheel_scale', 'r_gps_scale')
SCALE_LABELS = {'q_scale': 'IMU (Q)', 'r_wheel_scale': 'wheel (R)', 'r_gps_scale': 'GNSS (R)'}
GROUP_STYLE = {'r_wheel_scale': '-', 'q_scale': '--', 'r_gps_scale': ':'}


def _learned_adapters(adapter) -> list:
    from mamba_ekf.experiments.adapters import CombinedAdapter, LearnedAdapter
    if isinstance(adapter, LearnedAdapter):
        return [adapter]
    if isinstance(adapter, CombinedAdapter):
        return [a for part in adapter.adapters for a in _learned_adapters(part)]
    return []


def group_scores(adapter, n_ticks: int) -> dict[str, np.ndarray]:
    """Per-tick EWMA mismatch per noise group, recomputed exactly as on_tick did it."""
    out = {}
    for la in _learned_adapters(adapter):
        det = la.monitor.make_detector()
        series = {g: np.full(n_ticks, np.nan) for g in det.groups}
        for i in range(n_ticks):
            if np.isnan(la.predicted[i, 0]):
                continue
            det.update(la.predicted[i], la.observed[i])
            for g, v in det.group_scores().items():
                series[g][i] = v
        for g, v in series.items():
            out[g] = v
        out['_threshold'] = det.threshold
    return out


def run_methods(exp, out: Path, ep: dict, methods, train_seed: int) -> tuple:
    """Replay the episode with each method; returns (recording, {method: result dict})."""
    rec = runner.load_episode(ep, [str(exp.root)])
    results = {}
    for name in methods:
        if name not in exp.methods:
            raise SystemExit(f'unknown method {name!r}; expected one of {sorted(exp.methods)}')
        spec = exp.methods[name]
        if spec['type'] == 'estimator':
            raise SystemExit(f'{name}: estimator methods are not supported here')
        paths = runner._model_paths(exp, out, spec, train_seed) if method_models(spec) else {}
        adapter = runner.build_adapter(spec, paths, (out / 'predictions', ep['id']))
        res = replay(rec, adapter, noise=runner.method_noise(spec, exp.filter['noise']),
                     params=runner.method_localizer(spec, exp.filter['localizer']),
                     init_from_gt=exp.init_from_gt)
        mp = MetricParams(**{**asdict(exp.metric_params), **(spec.get('metrics') or {})})
        results[name] = {'label': spec['label'], 'res': res,
                         'err': error_series(rec, res, mp.align),
                         'groups': group_scores(adapter, len(res.tick_t)) if adapter else {}}
    return rec, results


def plot(rec, results: dict, path_stem: Path, title: str = '') -> list[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t0 = rec.imu_t[0]
    color = {m: SERIES[k % len(SERIES)] for k, m in enumerate(results)}
    learned = [m for m, r in results.items() if r['groups']]
    adaptive = [m for m, r in results.items() if r['res'].adaptive]
    panels = ['error'] + (['mismatch'] if learned else []) + (['scales'] if adaptive else [])
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 1.9 * len(panels) + 0.4),
                             sharex=True, squeeze=False)
    axes = dict(zip(panels, axes[:, 0]))
    for ax in axes.values():
        for name, start, end in rec.label_intervals():
            ax.axvspan(start - t0, end - t0, color='#9c9c9c', alpha=0.18, lw=0)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)

    ax = axes['error']
    for m, r in results.items():
        ax.plot(r['err'].t - t0, r['err'].pos, color=color[m], lw=1.6, label=r['label'])
    ax.set_ylabel('Position error [m]', fontsize=8)
    ax.set_ylim(bottom=0)
    for name, start, end in rec.label_intervals():
        ax.annotate(name, ((start - t0), 1.0), xycoords=('data', 'axes fraction'),
                    xytext=(2, -2), textcoords='offset points', fontsize=7, va='top',
                    color='#666666')
    ax.legend(fontsize=7, frameon=False, loc='upper right')

    if 'mismatch' in axes:
        ax = axes['mismatch']
        for m in learned:
            g = results[m]['groups']
            for group, values in g.items():
                if group.startswith('_'):
                    continue
                ax.plot(results[m]['res'].tick_t - t0, values, color=color[m], lw=1.2,
                        ls=GROUP_STYLE.get(group, '-'),
                        label=f'{results[m]["label"]}: {SCALE_LABELS.get(group, group)}')
            ax.axhline(g['_threshold'], color=color[m], lw=0.8, ls='-.', alpha=0.7)
        ax.set_yscale('log')
        ax.set_ylabel('Norm. mismatch\n(1 = nominal)', fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc='upper right')

    if 'scales' in axes:
        ax = axes['scales']
        for m in adaptive:
            res = results[m]['res']
            for k, key in enumerate(SCALE_NAMES):
                s = res.scales[:, k]
                if np.allclose(s, 1.0):
                    continue                     # never adapted: keep the panel readable
                ax.plot(res.tick_t - t0, s, color=color[m], lw=1.2, ls=GROUP_STYLE[key],
                        label=f'{results[m]["label"]}: {SCALE_LABELS[key]}')
        ax.set_yscale('log')
        ax.set_ylabel('Noise scale (× nominal)', fontsize=8)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False, loc='upper right')
    list(axes.values())[-1].set_xlabel('Time [s]', fontsize=8)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [path_stem.with_suffix(f'.{ext}') for ext in ('pdf', 'png')]
    for p in paths:
        fig.savefig(p, dpi=200)
    plt.close(fig)
    return paths


def worked_example(results_dir, config=None, recording=None, scenario='wheel_slip',
                   injection_seed=0, methods=('fixed', 'mamba'), train_seed=None,
                   log=print) -> list[Path]:
    out = Path(results_dir)
    if config is None:
        pointer = out / 'config_path.txt'
        if not pointer.exists():
            raise SystemExit('pass --config (no config_path.txt in the results directory)')
        config = pointer.read_text().strip()
    exp = load_experiment(config)
    runner.apply_tuning(exp, out)                 # tuned settings where available
    if not exp.eval_data:
        raise SystemExit('the experiment has no clean evaluation recordings (data.eval)')
    stems = {Path(p).stem: p for p in exp.eval_data}
    stem = recording or next(iter(stems))
    if stem not in stems:
        raise SystemExit(f'recording {stem!r} not in data.eval; choose from {sorted(stems)}')
    from mamba_ekf.experiments.inject import load_scenario
    sname, _ = load_scenario(scenario, [str(exp.root)])
    ep = {'id': f'{stem}|{sname}|{injection_seed}', 'path': stems[stem], 'recording': stem,
          'scenario': sname, 'scenario_spec': scenario, 'injection_seed': injection_seed}
    seed = exp.train_seeds[0] if train_seed is None else train_seed
    rec, results = run_methods(exp, out, ep, list(methods), seed)
    for m, r in results.items():
        log(f'[worked_example] {r["label"]}: position RMSE '
            f'{np.sqrt(np.mean(r["err"].pos ** 2)):.3f} m, max {r["err"].pos.max():.3f} m')
    stem_path = (out / 'analysis' / 'figures'
                 / f'worked_example_{runner._slug(stem)}_{runner._slug(sname)}_s{injection_seed}')
    paths = plot(rec, results, stem_path,
                 title=f'{stem}, {sname} (injection seed {injection_seed})')
    log(f'[worked_example] wrote {paths[0]} and .png')
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', help='results directory written by run_experiment')
    ap.add_argument('--config', help='experiment YAML (default: the one run_experiment used)')
    ap.add_argument('--recording', help='clean evaluation recording (stem; default: first)')
    ap.add_argument('--scenario', default='wheel_slip', help='scenario name or YAML path')
    ap.add_argument('--injection-seed', type=int, default=0)
    ap.add_argument('--methods', nargs='+', default=['fixed', 'mamba'])
    ap.add_argument('--train-seed', type=int, help='checkpoint seed (default: first)')
    args = ap.parse_args()
    worked_example(args.results, args.config, args.recording, args.scenario,
                   args.injection_seed, args.methods, args.train_seed)


if __name__ == '__main__':
    main()
