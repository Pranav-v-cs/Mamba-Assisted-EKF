"""Run comparison / ablation / sweep studies with multiple seeds.

    ros2 run mamba_ekf run_experiment config/experiments/paper.yaml -o results/paper -j 8

Stages (all cached and resumable; rerunning only computes what is missing):
  train    every model used by the selected studies x training seed
  tune     grid search of each method's ``tune`` parameters on the held-out tuning
           split (data.tune); the best values are then used by eval and analyze
  eval     every method x training seed x episode, where an episode is a clean
           evaluation recording, optionally with a scenario injected offline under
           one injection seed, or a recording with online-injected disturbances
  latency  per-tick inference latency and parameter count of each model (CPU)
  analyze  statistics, LaTeX/Markdown tables and figures (see analysis.py)
"""

import argparse
import json
import multiprocessing
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mamba_ekf.evaluation.metrics import MetricParams, compute_metrics
from mamba_ekf.evaluation.replay import replay
from mamba_ekf.experiments.config import (Experiment, load_experiment, method_models,
                                          stable_hash, tune_grid, with_params)
from mamba_ekf.localizer import LocalizerParams
from mamba_ekf.recording import Recording

STAGES = ('train', 'tune', 'eval', 'latency', 'analyze')
WORKER_MEMORY_GB = 1.5      # conservative peak RSS of one evaluation worker
RESERVED_MEMORY_GB = 4.0    # left for the desktop, browser and main process
MAX_AUTO_JOBS = 6


def available_memory_gb() -> float | None:
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return None


def safe_jobs() -> int:
    """Worker count that fits in currently available memory (and CPUs)."""
    cpus = max(1, (os.cpu_count() or 2) - 1)
    mem = available_memory_gb()
    if mem is None:
        return min(cpus, 2)
    by_memory = int((mem - RESERVED_MEMORY_GB) // WORKER_MEMORY_GB)
    return max(1, min(cpus, by_memory, MAX_AUTO_JOBS))


# --------------------------------------------------------------------- episodes
def episodes(exp: Experiment, tune: bool = False) -> list[dict]:
    """Evaluation episodes, or with ``tune`` the episodes of the tuning split."""
    out = []
    data = exp.tune_data if tune else exp.eval_data
    scenarios = exp.tuning.scenarios if tune else exp.scenarios
    seeds = exp.tuning.injection_seeds if tune else exp.injection_seeds
    include_clean = exp.tuning.include_clean if tune else exp.include_clean
    for path in data:
        stem = Path(path).stem
        if include_clean:
            out.append({'id': f'{stem}|clean|-', 'path': path, 'recording': stem,
                        'scenario': 'clean', 'injection_seed': None})
        for scenario in scenarios:
            sname = scenario if isinstance(scenario, str) else scenario.get('name', 'custom')
            for seed in seeds:
                out.append({'id': f'{stem}|{sname}|{seed}', 'path': path, 'recording': stem,
                            'scenario': sname, 'scenario_spec': scenario,
                            'injection_seed': seed})
    for path in ([] if tune else exp.eval_disturbed):
        stem = Path(path).stem
        out.append({'id': f'{stem}|recorded|-', 'path': path, 'recording': stem,
                    'scenario': 'recorded', 'injection_seed': None})
    return out


def load_episode(ep: dict, search_dirs) -> Recording:
    from mamba_ekf.experiments.inject import inject, load_scenario
    rec = Recording.load(ep['path'])
    if ep.get('scenario_spec') is None:
        return rec
    name, cfg = load_scenario(ep['scenario_spec'], search_dirs)
    return inject(rec, cfg, ep['injection_seed'], scenario_name=name)


# ----------------------------------------------------------------------- models
def model_path(out: Path, exp: Experiment, name: str, seed: int) -> Path:
    return out / 'models' / f'{name}_{exp.model_hash(name)}_s{seed}.pt'


def stage_train(exp: Experiment, out: Path, studies, log=print):
    from mamba_ekf.training.train import TrainConfig, train_model
    needed = sorted({m for name in exp.study_methods(studies)
                     for m in method_models(exp.methods[name])})
    index_path = out / 'models' / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for name in needed:
        for seed in exp.train_seeds:
            path = model_path(out, exp, name, seed)
            if path.exists():
                continue
            cfg = TrainConfig(**{**exp.models[name], 'seed': seed, 'device': exp.device})
            log(f'[train] {name} seed {seed}')
            summary = train_model(exp.train_data, cfg, str(path), log=lambda *_: None)
            index[path.name] = {'model': name, 'seed': seed, **summary,
                                'config': exp.models[name]}
            index_path.parent.mkdir(parents=True, exist_ok=True)
            index_path.write_text(json.dumps(index, indent=2))
            log(f'[train] {name} seed {seed}: val mse {summary["val_mse"]:.4f}, '
                f'{summary["params"]} params, {summary["train_seconds"]:.0f}s')


# ---------------------------------------------------------------------- methods
def prediction_file(root: Path, ckpt: str, window: int, mode: str, episode_id: str) -> Path:
    return Path(root) / f'{Path(ckpt).stem}_L{window}_{mode}' / f'{_slug(episode_id)}.npy'


def learned_parts(spec: dict) -> list[dict]:
    if spec['type'] == 'learned':
        return [spec]
    if spec['type'] == 'combined':
        return [p for part in spec['parts'] for p in learned_parts(part)]
    return []


def build_adapter(spec: dict, model_paths: dict[str, str], cache=None):
    """``cache``: (predictions root, episode id) to reuse precomputed predictions."""
    from mamba_ekf.experiments import adapters as A
    from mamba_ekf.monitor import MonitorParams
    t = spec['type']
    if t == 'fixed':
        return None
    if t == 'nis':
        return A.NISAdapter(**{k: spec[k] for k in ('sensors', 'ewma_alpha', 'threshold',
                                                    'gain', 'max_scale') if k in spec})
    if t == 'iae':
        return A.IAEAdapter(**{k: spec[k] for k in ('sensors', 'window', 'min_scale',
                                                    'max_scale') if k in spec})
    if t == 'sage_husa':
        return A.SageHusaAdapter(**{k: spec[k] for k in ('sensors', 'b', 'min_scale',
                                                         'max_scale') if k in spec})
    if t == 'oracle':
        return A.OracleAdapter(**{k: spec[k] for k in ('scale', 'sensors') if k in spec})
    if t == 'learned':
        adapter = A.LearnedAdapter(model_paths[spec['model']],
                                   MonitorParams(**spec.get('monitor', {})),
                                   groups=spec.get('groups'), device='cpu')
        if cache is not None:
            p = adapter.monitor.params
            adapter.cache_file = prediction_file(cache[0], model_paths[spec['model']],
                                                 p.window, p.mode, cache[1])
        return adapter
    if t == 'combined':
        return A.CombinedAdapter([build_adapter(p, model_paths, cache) or A.FixedAdapter()
                                  for p in spec['parts']])
    raise ValueError(t)


def flatten_metrics(m) -> tuple[dict, list[dict]]:
    d = asdict(m)
    events = d.pop('events')
    rec = [e['recovery_time'] for e in events]
    det = [e['detection_latency'] for e in events]

    def nanmean(xs):
        xs = [x for x in xs if x is not None and np.isfinite(x)]
        return float(np.mean(xs)) if xs else float('nan')

    d.update(
        n_events=len(events),
        event_rmse=nanmean([e['rmse_during'] for e in events]),
        event_peak=nanmean([e['peak_error'] for e in events]),
        recovery_time=nanmean(rec),
        recovered_frac=float(np.mean([np.isfinite(r) for r in rec])) if rec else float('nan'),
        detection_latency=nanmean(det),
        detected_frac=float(np.mean([np.isfinite(x) for x in det])) if det else float('nan'))
    return d, events


# ------------------------------------------------------------------------ eval
def _init_worker():
    import torch
    torch.set_num_threads(1)


def precompute_predictions(work: dict, out: Path, device: str, search_dirs, log=print):
    """Learned-model predictions for every episode, batched on ``device``, cached to disk.

    Predictions depend only on (checkpoint, window, mode, episode), so ablation and
    threshold variants of the same model share them.
    """
    import torch
    from mamba_ekf.monitor import MambaMonitor, MonitorParams
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    root = out / 'predictions'
    monitors, todo = {}, {}
    for ep, jobs in work.values():
        for job in jobs:
            for part in learned_parts(job['spec']):
                ckpt = job['model_paths'][part['model']]
                overrides = part.get('monitor', {})
                key = (ckpt, overrides.get('window'), overrides.get('mode', 'window'))
                if key not in monitors:
                    monitors[key] = MambaMonitor(
                        ckpt, MonitorParams(window=key[1], mode=key[2]), device=device)
                mon = monitors[key]
                path = prediction_file(root, ckpt, mon.params.window, mon.params.mode, ep['id'])
                if not path.exists():
                    todo.setdefault(ep['id'], (ep, {}))[1][path] = mon
    if not todo:
        return
    n = sum(len(v[1]) for v in todo.values())
    log(f'[predict] {n} prediction sets on {device}')
    start = time.perf_counter()
    for ep, targets in todo.values():
        rec = load_episode(ep, search_dirs)
        features = {}
        for path, mon in targets.items():
            rate = mon.rate_hz or 20.0
            if rate not in features:
                features[rate] = rec.features(rate)[1]
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, mon.predict_sequence(features[rate]))
    log(f'[predict] done in {time.perf_counter() - start:.0f}s')
    del monitors
    if device == 'cuda':
        torch.cuda.empty_cache()


def run_episode(ep: dict, jobs: list[dict], metric_params: dict, init_from_gt: bool,
                search_dirs, prediction_root=None) -> list[dict]:
    """Run several (method, seed) jobs on one episode; returns result records."""
    rec = load_episode(ep, search_dirs)
    results = []
    for job in jobs:
        start = time.perf_counter()
        try:
            cache = (prediction_root, ep['id']) if prediction_root else None
            adapter = build_adapter(job['spec'], job['model_paths'], cache)
            params = LocalizerParams(**job['spec'].get('localizer', {}))
            res = replay(rec, adapter, params=params, init_from_gt=init_from_gt)
            run, events = flatten_metrics(compute_metrics(rec, res, MetricParams(**metric_params)))
            results.append({**job['meta'], 'status': 'ok', 'metrics': run, 'events': events,
                            'seconds': time.perf_counter() - start})
        except Exception:
            results.append({**job['meta'], 'status': 'error',
                            'error': traceback.format_exc(), 'seconds': 0.0})
    return results


def _model_paths(exp, out, spec, seed) -> dict[str, str]:
    paths = {m: str(model_path(out, exp, m, seed)) for m in method_models(spec)}
    missing = [p for p in paths.values() if not Path(p).exists()]
    if missing:
        raise SystemExit(f'missing checkpoints (run the train stage): {missing}')
    return paths


def _add_jobs(work, store, eps, spec, mhash, seed, paths) -> int:
    added = 0
    for ep in eps:
        key = f'{mhash}_s{"-" if seed is None else seed}_{_slug(ep["id"])}'
        if (store / f'{key}.json').exists():
            continue
        meta = {'key': key, 'method_hash': mhash, 'type': spec['type'], 'train_seed': seed,
                'episode': ep['id'], 'recording': ep['recording'], 'scenario': ep['scenario'],
                'injection_seed': ep['injection_seed']}
        work.setdefault(ep['id'], (ep, []))[1].append(
            {'spec': spec, 'model_paths': paths, 'meta': meta})
        added += 1
    return added


def _execute(work: dict, total: int, exp: Experiment, out: Path, store: Path, n_jobs: int,
             tag: str, log=print):
    """Run queued jobs (grouped by episode) and store one JSON per run in ``store``."""
    store.mkdir(parents=True, exist_ok=True)
    if not total:
        log(f'[{tag}] all runs cached')
        return
    precompute_predictions(work, out, exp.device, [str(exp.root)], log)
    log(f'[{tag}] {total} runs over {len(work)} episodes with {n_jobs} workers')

    args = (asdict(exp.metric_params), exp.init_from_gt, [str(exp.root)],
            str(out / 'predictions'))
    done = errors = 0
    start = time.perf_counter()

    def handle(results):
        nonlocal done, errors
        for r in results:
            done += 1
            if r['status'] != 'ok':
                errors += 1
                log(f'[{tag}] ERROR {r["key"]}\n{r["error"]}')
                continue
            (store / f'{r["key"]}.json').write_text(json.dumps(_nan_to_none(r)))
        rate = done / (time.perf_counter() - start)
        log(f'[{tag}] {done}/{total} ({rate:.1f} runs/s, eta {(total - done) / rate:.0f}s)')

    if n_jobs <= 1:
        _init_worker()
        for ep, jobs in work.values():
            handle(run_episode(ep, jobs, *args))
    else:
        # spawn, not fork: forking after torch has started threads can deadlock.
        # Refer to worker functions via the importable module: under spawn, functions
        # of a module run as __main__ (python -m ...runner) cannot be pickled.
        from mamba_ekf.experiments import runner as mod
        ctx = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(n_jobs, mp_context=ctx, initializer=mod._init_worker) as pool:
            futures = [pool.submit(mod.run_episode, ep, jobs, *args)
                       for ep, jobs in work.values()]
            for f in as_completed(futures):
                handle(f.result())
    if errors:
        raise SystemExit(f'{errors} runs failed (see log); successful runs were cached')


def stage_eval(exp: Experiment, out: Path, studies, n_jobs: int, log=print):
    eps = episodes(exp)
    if not eps:
        raise SystemExit('no evaluation episodes: set data.eval or data.eval_disturbed')
    store = out / 'runs'
    work, total, seen = {}, 0, set()
    for name in exp.study_methods(studies):
        spec = exp.methods[name]
        if spec.get('tune') and name not in exp.tuned:
            raise SystemExit(f'method {name} has a tune grid but no tuning result: '
                             'run the tune stage first')
        mhash = exp.method_hash(name)
        if mhash in seen:                         # identical definitions run once
            continue
        seen.add(mhash)
        for seed in (exp.train_seeds if method_models(spec) else [None]):
            total += _add_jobs(work, store, eps, spec, mhash, seed,
                               _model_paths(exp, out, spec, seed))
    _execute(work, total, exp, out, store, n_jobs, 'eval', log)


# ----------------------------------------------------------------------- tuning
def _tuning_file(exp: Experiment, out: Path, name: str) -> Path:
    return out / 'tuning' / f'{name}_{exp.tune_hash(name)}.json'


def stage_tune(exp: Experiment, out: Path, studies, n_jobs: int, log=print):
    """Grid-search each method's ``tune`` parameters on the tuning split.

    Every method is tuned the same way (same episodes, objective and constraint),
    learned methods with the first training seed. The selection never sees the
    evaluation data.
    """
    names = [n for n in exp.study_methods(studies) if exp.methods[n].get('tune')]
    if not names:
        return
    eps = episodes(exp, tune=True)
    store = out / 'tuning' / 'runs'
    candidates = {}                               # method -> [(params, spec, hash)]
    work, total, seen = {}, 0, set()
    for name in names:
        base = exp.methods[name]
        seed = exp.train_seeds[0] if method_models(base) else None
        paths = _model_paths(exp, out, base, seed) if seed is not None else {}
        candidates[name] = []
        for params in tune_grid(base):
            spec = with_params(base, params)
            chash = stable_hash({'spec': {k: v for k, v in spec.items() if k != 'label'},
                                 'tune': exp.tune_hash(name)})
            candidates[name].append((params, spec, chash))
            if chash not in seen:
                seen.add(chash)
                total += _add_jobs(work, store, eps, spec, chash, seed, paths)
    log(f'[tune] {len(names)} methods, '
        f'{sum(len(c) for c in candidates.values())} candidates, {len(eps)} tuning episodes')
    _execute(work, total, exp, out, store, n_jobs, 'tune', log)

    objective, cap = exp.tuning.objective, exp.tuning.max_false_alarm
    for name, cands in candidates.items():
        table = []
        for params, _, chash in cands:
            runs = [json.loads(p.read_text())['metrics'] for p in store.glob(f'{chash}_*.json')]
            values = [r[objective] for r in runs if r.get(objective) is not None]
            fa = [r['false_alarm_rate'] for r in runs if r.get('false_alarm_rate') is not None]
            table.append({'params': params, 'objective': float(np.mean(values)) if values else None,
                          'false_alarm': float(np.mean(fa)) if fa else None, 'n': len(values)})
        feasible = [r for r in table if r['objective'] is not None
                    and (cap is None or r['false_alarm'] is None or r['false_alarm'] <= cap)]
        if not feasible:
            raise SystemExit(f'[tune] {name}: no candidate satisfies the constraints')
        best = min(feasible, key=lambda r: r['objective'])
        path = _tuning_file(exp, out, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'method': name, 'objective': objective,
                                    'max_false_alarm': cap, 'best': best['params'],
                                    'candidates': table}, indent=2))
        log(f'[tune] {name}: {best["params"]} ({objective} {best["objective"]:.3f})')
    apply_tuning(exp, out)


def apply_tuning(exp: Experiment, out: Path, strict: bool = False):
    """Replace tunable methods' definitions with their tuned values (if available)."""
    for name in list(exp.methods):
        spec = exp.methods[name]
        if not spec.get('tune') or name in exp.tuned:
            continue
        path = _tuning_file(exp, out, name)
        if not path.exists():
            if strict:
                raise SystemExit(f'no tuning result for {name}: run the tune stage first')
            continue
        best = json.loads(path.read_text())['best']
        tuned = with_params(spec, best)
        tuned['label'] = spec['label']
        tuned['tuned'] = best                     # recorded in the definition hash
        exp.methods[name] = tuned
        exp.tuned[name] = best


# --------------------------------------------------------------------- latency
def stage_latency(exp: Experiment, out: Path, studies, iters=200, log=print):
    import torch
    from mamba_ekf.features import FEATURES
    from mamba_ekf.models import count_parameters
    from mamba_ekf.monitor import MambaMonitor, MonitorParams
    path = out / 'latency.json'
    table = json.loads(path.read_text()) if path.exists() else {}
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    for name in sorted({m for n in exp.study_methods(studies)
                        for m in method_models(exp.methods[n])}):
        key = f'{name}_{exp.model_hash(name)}'
        if key in table:
            continue
        ckpt = str(model_path(out, exp, name, exp.train_seeds[0]))
        window = exp.models[name]['window']
        entry = {'model': name, 'arch': exp.models[name]['arch'], 'window': window}
        for mode in ('window', 'stream'):
            try:
                mon = MambaMonitor(ckpt, MonitorParams(mode=mode), device='cpu')
            except ValueError:
                entry[f'{mode}_ms'] = entry[f'{mode}_p95_ms'] = None
                continue
            entry['params'] = count_parameters(mon.model)
            lat = []
            for _ in range(window + 10 + iters):
                o = mon.push(rng.normal(size=len(FEATURES)))
                if o is not None:
                    lat.append(o.latency_s * 1e3)
            lat = np.asarray(lat[10:])
            entry[f'{mode}_ms'] = float(lat.mean())
            entry[f'{mode}_p95_ms'] = float(np.percentile(lat, 95))
        table[key] = entry
        log(f'[latency] {name}: ' + ', '.join(
            f'{m} {entry[f"{m}_ms"]:.2f} ms' for m in ('window', 'stream')
            if entry.get(f'{m}_ms') is not None))
        path.write_text(json.dumps(table, indent=2))


# ----------------------------------------------------------------------- utils
def _slug(s: str) -> str:
    return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in s)


def _nan_to_none(x):
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan_to_none(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', help='experiment YAML')
    ap.add_argument('-o', '--out', help='output directory (default: results/<name>)')
    ap.add_argument('-j', '--jobs', type=int,
                    help='evaluation worker processes (default: sized to available memory, '
                         f'~{WORKER_MEMORY_GB} GB each)')
    ap.add_argument('--studies', nargs='+', help='subset of studies (default: all)')
    ap.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES))
    args = ap.parse_args()

    exp = load_experiment(args.config)
    out = Path(args.out or Path('results') / exp.name)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'experiment.yaml').write_text(Path(args.config).read_text())   # snapshot
    (out / 'config_path.txt').write_text(str(Path(args.config).resolve()))
    if args.studies:
        unknown = set(args.studies) - set(exp.studies)
        if unknown:
            raise SystemExit(f'unknown studies {sorted(unknown)}')

    if 'train' in args.stages:
        stage_train(exp, out, args.studies)
    jobs = args.jobs or safe_jobs()
    mem = available_memory_gb()
    if ({'tune', 'eval'} & set(args.stages) and mem is not None
            and jobs * WORKER_MEMORY_GB > mem - RESERVED_MEMORY_GB):
        print(f'WARNING: {jobs} workers may need ~{jobs * WORKER_MEMORY_GB:.0f} GB '
              f'but only {mem:.1f} GB is available; consider -j {safe_jobs()}')
    if 'tune' in args.stages:
        stage_tune(exp, out, args.studies, jobs)
    apply_tuning(exp, out)
    if 'eval' in args.stages:
        stage_eval(exp, out, args.studies, jobs)
    if 'latency' in args.stages:
        stage_latency(exp, out, args.studies)
    if 'analyze' in args.stages:
        from mamba_ekf.experiments.analysis import analyze
        analyze(exp, out, args.studies)


if __name__ == '__main__':
    main()
