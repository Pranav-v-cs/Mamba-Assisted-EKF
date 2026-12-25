"""Run comparison / ablation / sweep studies with multiple seeds.

    ros2 run mamba_ekf run_experiment config/experiments/paper.yaml -o results/paper -j 8

Stages (all cached and resumable; rerunning only computes what is missing):
  train    every model used by the selected studies x training seed
  baseline each trained model against linear predictors with and without history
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

from mamba_ekf.esekf import NoiseParams
from mamba_ekf.evaluation.metrics import MetricParams, compute_metrics
from mamba_ekf.evaluation.replay import replay
from mamba_ekf.experiments.config import (Experiment, load_experiment, method_models,
                                          stable_hash, tune_grid, with_params)
from mamba_ekf.localizer import LocalizerParams
from mamba_ekf.recording import Recording

STAGES = ('train', 'baseline', 'tune', 'eval', 'latency', 'analyze')
# Measured 2026-12-24: a worker replaying cached predictions peaks at ~0.15 GB (it no
# longer imports torch); 0.4 leaves room for long recordings. Replay throughput scales
# linearly up to one worker per physical core and barely past it (Ryzen 7 4800H: 9.6
# replays/s with 8 workers, 10.5 with 15), so the cap is the physical core count.
WORKER_MEMORY_GB = 0.4
RESERVED_MEMORY_GB = 4.0    # left for the desktop, browser and main process
MAX_AUTO_JOBS = max(1, (os.cpu_count() or 2) // 2)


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
    return out + ([] if tune else _disturbed_episodes(exp))


def _disturbed_episodes(exp: Experiment) -> list[dict]:
    out = []
    for path in exp.eval_disturbed:
        stem = Path(path).stem
        out.append({'id': f'{stem}|recorded|-', 'path': path, 'recording': stem,
                    'scenario': 'recorded', 'injection_seed': None})
    return out


def sweep_episodes(exp: Experiment, names) -> list[dict]:
    """Episodes of the given severity sweeps (clean eval recordings x value x seed)."""
    out = []
    for name in names:
        sw = exp.sweeps[name]
        for path in exp.eval_data:
            stem = Path(path).stem
            for value, spec in sw['specs'].items():
                for seed in sw['injection_seeds']:
                    out.append({'id': f'{stem}|{spec["name"]}|{seed}', 'path': path,
                                'recording': stem, 'scenario': spec['name'],
                                'scenario_spec': spec, 'injection_seed': seed,
                                'sweep': name, 'sweep_value': value})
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
            log(f'[train] {name} seed {seed}: val mse {summary["val_mse"]:.4f} '
                f'(linear {summary["linear_val_mse"]:.4f}, skill {summary["skill"]:+.2f}), '
                f'{summary["params"]} params, {summary["train_seconds"]:.0f}s')


def stage_baseline(exp: Experiment, out: Path, studies, log=print):
    """Score every trained model against linear predictors that also see past samples."""
    from mamba_ekf.training.train import history_baseline
    path = out / 'models' / 'history_baseline.json'
    table = json.loads(path.read_text()) if path.exists() else {}
    fits: dict = {}
    for name in sorted({m for n in exp.study_methods(studies)
                        for m in method_models(exp.methods[n])}):
        for seed in exp.train_seeds:
            ckpt = model_path(out, exp, name, seed)
            if 'per_recording' in table.get(ckpt.name, {}):
                continue                          # (older entries lack per-recording MSEs)
            if not ckpt.exists():
                raise SystemExit(f'missing checkpoint (run the train stage): {ckpt}')
            r = history_baseline(str(ckpt), exp.train_data, device=exp.device, cache=fits)
            table[ckpt.name] = r
            path.write_text(json.dumps(table, indent=2))
            log(f'[baseline] {name} seed {seed}: net {r["net"]:.4f}, linear '
                + ', '.join(f'{k} lags {v:.4f}' for k, v in r['linear'].items()))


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
    from mamba_ekf.monitor_meta import CachedMonitor, MonitorMeta, MonitorParams, meta_path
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
        ckpt = model_paths[spec['model']]
        params = MonitorParams(**spec.get('monitor', {}))
        monitor = None
        if cache is not None and meta_path(ckpt).exists():
            # torch-free monitor; only valid while the prediction file exists
            monitor = CachedMonitor(MonitorMeta.load(meta_path(ckpt)), params)
            path = prediction_file(cache[0], ckpt, monitor.params.window,
                                   monitor.params.mode, cache[1])
            if not path.exists():
                monitor = None
        adapter = A.LearnedAdapter(ckpt, params, groups=spec.get('groups'), device='cpu',
                                   monitor=monitor, gps=spec.get('gps'))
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
    """Scalar metrics and per-event metrics; the detection curve is in ``m.roc``."""
    d = asdict(m)
    events = d.pop('events')
    d.pop('roc', None)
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
    """One thread per worker. torch is not imported here: with cached predictions a
    worker never needs it (saves ~0.5 GB per worker); if it is loaded later the
    thread environment variables set by the parent still apply."""
    import sys
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)


def precompute_predictions(work: dict, out: Path, device: str, search_dirs, log=print):
    """Learned-model predictions for every episode, batched on ``device``, cached to disk.

    Predictions depend only on (checkpoint, window, mode, episode), so ablation and
    threshold variants of the same model share them.
    """
    import torch
    from mamba_ekf.monitor import MambaMonitor, MonitorParams
    from mamba_ekf.monitor_meta import meta_path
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
                    if not meta_path(ckpt).exists():       # lets workers skip torch
                        monitors[key].meta().save(meta_path(ckpt))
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
            mon.check_recording(rec)
            rate = mon.rate_hz or 20.0
            layout = (rate, mon.features)
            if layout not in features:
                features[layout] = rec.features(rate, mon.features)[1]
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, mon.predict_sequence(features[layout]))
    log(f'[predict] done in {time.perf_counter() - start:.0f}s')
    del monitors
    if device == 'cuda':
        torch.cuda.empty_cache()


def method_noise(spec: dict, base: dict | None = None) -> NoiseParams:
    """Nominal filter noise of a method: the experiment's filter noise ``base`` (from
    config/localization.yaml; None: NoiseParams defaults), times noise_scale, then the
    method's overrides."""
    base = NoiseParams(**base) if base else NoiseParams()
    scale = float(spec.get('noise_scale', 1.0))
    values = {f: getattr(base, f) * scale for f in NoiseParams.__dataclass_fields__}
    values.update(spec.get('noise') or {})
    return NoiseParams(**values)


def method_localizer(spec: dict, base: dict | None = None) -> LocalizerParams:
    """Localizer settings of a method: the experiment's (``base``) with its overrides."""
    return LocalizerParams(**{**(base or {}), **spec.get('localizer', {})})


def run_episode(ep: dict, jobs: list[dict], metric_params: dict, init_from_gt: bool,
                search_dirs, prediction_root=None) -> list[dict]:
    """Run several (method, seed) jobs on one episode; returns result records."""
    from mamba_ekf.experiments.estimators import EpisodeSkipped, run_estimator
    rec = load_episode(ep, search_dirs)
    results = []
    for job in jobs:
        start = time.perf_counter()
        spec = job['spec']
        try:
            if spec['type'] == 'estimator':
                res = run_estimator(spec, rec, ep, init_from_gt,
                                    root=search_dirs[0] if search_dirs else '.')
            else:
                cache = (prediction_root, ep['id']) if prediction_root else None
                adapter = build_adapter(spec, job['model_paths'], cache)
                filt = job.get('filter') or {}
                params = method_localizer(spec, filt.get('localizer'))
                res = replay(rec, adapter, noise=method_noise(spec, filt.get('noise')),
                             params=params,
                             init_from_gt=init_from_gt)
            mp = MetricParams(**{**metric_params, **(spec.get('metrics') or {})})
            metrics = compute_metrics(rec, res, mp)
            run, events = flatten_metrics(metrics)
            results.append({**job['meta'], 'status': 'ok', 'metrics': run, 'events': events,
                            'roc': metrics.roc, 'seconds': time.perf_counter() - start})
        except EpisodeSkipped as e:
            results.append({**job['meta'], 'status': 'skipped', 'error': str(e),
                            'seconds': 0.0})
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


def _add_jobs(work, store, eps, spec, mhash, seed, paths, filt=None) -> int:
    """Queue (spec, seed) on every uncached episode; ``filt``: the experiment's nominal
    filter settings ({'noise', 'localizer'})."""
    added = 0
    for ep in eps:
        key = f'{mhash}_s{"-" if seed is None else seed}_{_slug(ep["id"])}'
        if (store / f'{key}.json').exists():
            continue
        meta = {'key': key, 'method_hash': mhash, 'type': spec['type'], 'train_seed': seed,
                'episode': ep['id'], 'recording': ep['recording'], 'scenario': ep['scenario'],
                'injection_seed': ep['injection_seed']}
        work.setdefault(ep['id'], (ep, []))[1].append(
            {'spec': spec, 'model_paths': paths, 'meta': meta,
             'filter': {k: filt[k] for k in ('noise', 'localizer')} if filt else None})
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
    done = errors = skipped = 0
    start = time.perf_counter()

    def handle(results):
        nonlocal done, errors, skipped
        for r in results:
            done += 1
            if r['status'] == 'skipped':
                skipped += 1
                continue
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
        for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ.setdefault(var, '1')       # inherited by the spawned workers
        with ProcessPoolExecutor(n_jobs, mp_context=ctx, initializer=mod._init_worker) as pool:
            futures = [pool.submit(mod.run_episode, ep, jobs, *args)
                       for ep, jobs in work.values()]
            for f in as_completed(futures):
                handle(f.result())
    if skipped:
        log(f'[{tag}] {skipped} runs skipped (estimator has no result for the episode)')
    if errors:
        raise SystemExit(f'{errors} runs failed (see log); successful runs were cached')


def stage_eval(exp: Experiment, out: Path, studies, n_jobs: int, log=print):
    eps = episodes(exp)
    if not eps:
        raise SystemExit('no evaluation episodes: set data.eval or data.eval_disturbed')
    store = out / 'runs'
    work, total = {}, 0
    by_hash = {}                                  # identical definitions run once
    for name in exp.study_methods(studies):
        spec = exp.methods[name]
        if spec.get('tune') and name not in exp.tuned:
            raise SystemExit(f'method {name} has a tune grid but no tuning result: '
                             'run the tune stage first')
        sweeps = {sw for s in exp.studies.values() if name in s.methods
                  and (studies is None or s.name in studies) for sw in s.sweeps}
        entry = by_hash.setdefault(exp.method_hash(name), (spec, set()))
        entry[1].update(sweeps)
    for mhash, (spec, sweeps) in by_hash.items():
        method_eps = eps + sweep_episodes(exp, sorted(sweeps))
        for seed in (exp.train_seeds if method_models(spec) else [None]):
            total += _add_jobs(work, store, method_eps, spec, mhash, seed,
                               _model_paths(exp, out, spec, seed), exp.filter)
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
                total += _add_jobs(work, store, eps, spec, chash, seed, paths, exp.filter)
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
        scored = [r for r in table if r['objective'] is not None]
        if not scored:
            raise SystemExit(f'[tune] {name}: no candidate produced the objective {objective}')
        feasible = [r for r in scored
                    if cap is None or r['false_alarm'] is None or r['false_alarm'] <= cap]
        constraint_met = bool(feasible)
        if feasible:
            best = min(feasible, key=lambda r: r['objective'])
        else:
            # nothing meets the false-alarm cap: take the quietest candidate (ties: the
            # better objective) rather than stopping the run, and record that
            best = min(scored, key=lambda r: (r['false_alarm'], r['objective']))
            log(f'[tune] WARNING {name}: no candidate meets max_false_alarm={cap}; '
                f'falling back to the lowest false-alarm rate '
                f'({best["false_alarm"]:.3f}) with {best["params"]}')
        path = _tuning_file(exp, out, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'method': name, 'objective': objective,
                                    'max_false_alarm': cap, 'constraint_met': constraint_met,
                                    'best': best['params'], 'candidates': table}, indent=2))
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
        result = json.loads(path.read_text())
        best = result['best']
        tuned = with_params(spec, best)
        tuned['label'] = spec['label']
        tuned['tuned'] = best                     # recorded in the definition hash
        exp.methods[name] = tuned
        exp.tuned[name] = best
        if not result.get('constraint_met', True):
            exp.tuning_unmet.append(name)


# --------------------------------------------------------------------- latency
def stage_latency(exp: Experiment, out: Path, studies, iters=200, log=print):
    import torch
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
                o = mon.push(rng.normal(size=len(mon.features)))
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
    if 'baseline' in args.stages:
        stage_baseline(exp, out, args.studies)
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
