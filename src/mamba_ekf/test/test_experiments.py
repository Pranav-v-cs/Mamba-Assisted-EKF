import json

import numpy as np
import pytest
import yaml
from conftest import SLIP_SCENARIO, make_recording

from mamba_ekf.evaluation.metrics import compute_metrics
from mamba_ekf.evaluation.replay import replay
from mamba_ekf.experiments.adapters import (CombinedAdapter, IAEAdapter, LearnedAdapter,
                                            NISAdapter, OracleAdapter, SageHusaAdapter)
from mamba_ekf.experiments.inject import inject
from mamba_ekf.features import FEATURES, TARGETS
from mamba_ekf.localizer import LocalizerParams
from mamba_ekf.models import build_model, save_checkpoint
from mamba_ekf.monitor import MambaMonitor, MonitorParams


@pytest.fixture(scope='module')
def clean():
    return make_recording(duration=60.0, seed=3, name='clean')


@pytest.fixture(scope='module')
def slipped(clean):
    return inject(clean, SLIP_SCENARIO, seed=0, scenario_name='slip')


def checkpoint(tmp_path, arch='mamba', window=20):
    model = build_model(arch, len(FEATURES), len(TARGETS), backend='ref', d_model=16,
                        n_layers=1)
    rng = np.random.default_rng(0)
    path = tmp_path / f'{arch}.pt'
    save_checkpoint(path, model, rng.normal(size=6), rng.uniform(0.5, 2.0, 6),
                    np.full(4, 0.05), extra={'rate_hz': 20.0, 'window': window})
    return str(path)


# ----------------------------------------------------------------- injection
def test_offline_injection_matches_scenario(clean, slipped):
    assert slipped.label_intervals() == [('wheel_slip', pytest.approx(20.0, abs=0.11),
                                          pytest.approx(28.0, abs=0.11))]
    assert slipped.event_types() == {'wheel_slip': 'wheel_slip'}
    during = (clean.wheel_t >= 20.5) & (clean.wheel_t < 27.5)
    assert np.allclose(slipped.wheel[during, 0], 2.0 * clean.wheel[during, 0])
    assert np.allclose(slipped.wheel[~during & (clean.wheel_t < 19.5), 0],
                       clean.wheel[~during & (clean.wheel_t < 19.5), 0])
    assert np.array_equal(slipped.imu, clean.imu)


def test_offline_injection_dropout_and_seeds(clean):
    scenario = {'events': [{'type': 'gps_dropout', 'start': 10, 'duration': 10},
                           {'type': 'imu_noise', 'start': 30, 'duration': 5}]}
    a, b, c = (inject(clean, scenario, seed=s) for s in (0, 0, 1))
    assert len(a.gps_t) < len(clean.gps_t)
    assert not ((a.gps_t >= 10.0) & (a.gps_t < 20.0)).any()
    assert np.array_equal(a.imu, b.imu) and not np.array_equal(a.imu, c.imu)
    with pytest.raises(ValueError, match='clean recording'):
        inject(a, scenario, seed=0)


# ------------------------------------------------------------------- adapters
def test_oracle_inflates_only_during_event(slipped):
    res = replay(slipped, OracleAdapter(scale=50.0), init_from_gt=True)
    inside = (res.tick_t >= 20.0) & (res.tick_t < 28.0)
    assert np.all(res.scales[inside, 1] == 50.0)
    assert np.all(res.scales[~inside, 1] == 1.0)
    assert np.all(res.scales[:, [0, 2]] == 1.0)


@pytest.mark.parametrize('adapter', [NISAdapter(sensors=['wheel']),
                                     IAEAdapter(sensors=['wheel'], window=10)])
def test_innovation_adapters_react_to_slip(slipped, adapter):
    res = replay(slipped, adapter, init_from_gt=True)
    onset = (res.tick_t >= 20.0) & (res.tick_t < 21.0)
    assert res.scales[onset, 1].max() > 1.0
    # Sustained slip is absorbed: wheel odometry dominates the speed estimate, so the
    # innovations shrink back once the filter has followed the biased readings. This
    # is the limitation of instantaneous-residual adaptation the learned model targets.
    sustained = (res.tick_t >= 23.0) & (res.tick_t < 28.0)
    assert res.scales[sustained, 1].max() < res.scales[onset, 1].max()
    m = compute_metrics(slipped, res)
    assert np.isfinite(m.false_alarm_rate)


@pytest.mark.parametrize('adapter', [IAEAdapter(sensors=['wheel'], window=20),
                                     SageHusaAdapter(sensors=['wheel'], b=0.97)])
def test_covariance_estimators_track_noisier_sensor(clean, adapter):
    # zero-mean extra wheel noise (std 0.3 vs nominal 0.05): the estimated R must grow
    noisy = inject(clean, {'events': [{'type': 'wheel_noise', 'start': 20, 'duration': 15,
                                       'v_std': 0.3, 'w_std': 0.3}]}, seed=0)
    res = replay(noisy, adapter, init_from_gt=True)
    before = (res.tick_t >= 10) & (res.tick_t < 20)
    during = (res.tick_t >= 28) & (res.tick_t < 35)
    assert res.scales[during, 1].mean() > 5.0 * res.scales[before, 1].mean()
    R = adapter.R_override['wheel']
    assert np.allclose(R, R.T) and np.all(np.linalg.eigvalsh(R) > 0)


def test_covariance_safeguard_keeps_estimate_positive_definite():
    from mamba_ekf.experiments.adapters import IAEAdapter
    a = IAEAdapter(min_scale=0.1, max_scale=10.0)
    R_nom = np.diag([0.01, 0.04])
    R = a.safeguard(np.array([[-1.0, 0.2], [0.3, 5.0]]), R_nom)
    w = np.linalg.eigvalsh(R)
    assert np.allclose(R, R.T) and w.min() >= 0.1 * 0.01 - 1e-12 and w.max() <= 10 * 0.04 + 1e-12


def test_combined_adapter_takes_elementwise_max(slipped):
    res = replay(slipped, CombinedAdapter([OracleAdapter(scale=5.0, sensors=['wheel']),
                                           NISAdapter(sensors=['wheel'])]), init_from_gt=True)
    inside = (res.tick_t >= 20.0) & (res.tick_t < 28.0)
    assert np.all(res.scales[inside, 1] >= 5.0)


def test_robust_localizer_runs(slipped):
    res = replay(slipped, params=LocalizerParams(wheel_robust_chi2=5.99, gps_robust_chi2=5.99),
                 init_from_gt=True)
    assert np.isfinite(compute_metrics(slipped, res).rmse_pos)


@pytest.mark.parametrize('arch,mode', [('mamba', 'window'), ('mamba', 'stream'),
                                       ('gru', 'stream'), ('tcn', 'window')])
def test_offline_learned_adapter_matches_live_monitor(tmp_path, slipped, arch, mode):
    path = checkpoint(tmp_path, arch)
    live = replay(slipped, MambaMonitor(path, MonitorParams(mode=mode), device='cpu'),
                  init_from_gt=True)
    offline = replay(slipped, LearnedAdapter(path, MonitorParams(mode=mode)), init_from_gt=True)
    assert np.allclose(live.scales, offline.scales, rtol=1e-3, atol=1e-3)
    assert np.allclose(live.state, offline.state, atol=1e-4)


def test_learned_adapter_group_ablation(tmp_path, slipped):
    res = replay(slipped, LearnedAdapter(checkpoint(tmp_path), groups=['r_wheel_scale']))
    assert np.all(res.scales[:, 0] == 1.0)
    with pytest.raises(ValueError, match='unknown adaptation groups'):
        LearnedAdapter(checkpoint(tmp_path), groups=['bogus'])


# ------------------------------------------------------------------ pipeline
def write_experiment(tmp_path):
    for split, n, seed in (('train', 2, 10), ('tune', 1, 30), ('eval', 2, 20)):
        (tmp_path / f'data/{split}').mkdir(parents=True, exist_ok=True)
        for i in range(n):
            make_recording(duration=60.0, seed=seed + i, name=f'{split}{i}').save(
                tmp_path / f'data/{split}/{split}{i}.npz', rate_hz=20.0)
    detector = {'monitor.threshold': [2.0, 4.0]}
    cfg = {
        'name': 'tiny', 'device': 'cpu',
        'data': {'train': ['data/train/*.npz'], 'tune': ['data/tune/*.npz'],
                 'eval': ['data/eval/*.npz']},
        'evaluation': {'scenarios': [
            {'name': 'slip', 'events': [{'type': 'wheel_slip', 'start': 25, 'duration': 8,
                                         'v_factor': 2.0}]},
            {'name': 'gps', 'events': [{'type': 'gps_bias', 'start': 25, 'duration': 8}]}],
            'injection_seeds': [0, 1], 'init_from_gt': True},
        'tuning': {'injection_seeds': [7]},
        'training': {'seeds': [0, 1], 'defaults': {'epochs': 1, 'window': 20, 'stride': 20}},
        'x-grids': {'unused': 1},
        'models': {'mamba': {'arch': 'mamba', 'model': {'d_model': 8, 'n_layers': 1}},
                   'mamba_w10': {'base': 'mamba', 'window': 10},
                   'gru': {'arch': 'gru', 'model': {'d_model': 8, 'n_layers': 1}}},
        'methods': {
            'fixed': {'type': 'fixed', 'label': 'ESEKF'},
            'robust': {'type': 'fixed', 'localizer': {'wheel_robust_chi2': 5.99}},
            'nis': {'type': 'nis', 'tune': {'threshold': [2.0, 4.0]}},
            'iae': {'type': 'iae', 'window': 10, 'tune': {'window': [5, 10]}},
            'sage_husa': {'type': 'sage_husa'},
            'gru': {'type': 'learned', 'model': 'gru', 'tune': detector},
            'mamba': {'type': 'learned', 'model': 'mamba', 'label': 'Mamba (ours)',
                      'tune': detector},
            'mamba_w10': {'type': 'learned', 'model': 'mamba_w10'},
            'no_q': {'type': 'learned', 'model': 'mamba', 'groups': ['r_wheel_scale']},
            'hybrid': {'type': 'combined', 'parts': ['mamba', {'type': 'nis',
                                                               'sensors': ['gps']}],
                       'tune': {'parts.1.threshold': [2.0, 4.0]}},
            'oracle': {'type': 'oracle'}},
        'studies': {
            'comparison': {'methods': ['fixed', 'robust', 'nis', 'iae', 'sage_husa', 'gru',
                                       'mamba', 'hybrid', 'oracle'], 'reference': 'mamba'},
            'ablation': {'methods': ['mamba', 'no_q'], 'reference': 'mamba'},
            'context': {'methods': ['mamba_w10', 'mamba'], 'reference': 'mamba',
                        'sweep': {'param': 'L', 'values': {'mamba_w10': 10, 'mamba': 20}}}},
    }
    path = tmp_path / 'exp.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def test_config_validation(tmp_path):
    from mamba_ekf.experiments.config import load_experiment, tune_grid, with_params
    path = write_experiment(tmp_path)
    exp = load_experiment(path)
    assert exp.models['mamba_w10']['window'] == 10
    assert exp.models['mamba_w10']['model'] == {'d_model': 8, 'n_layers': 1}
    assert exp.method_hash('mamba') != exp.method_hash('no_q')
    assert exp.method_hash('mamba') == load_experiment(path).method_hash('mamba')
    assert exp.analysis.unit == 'recording'
    grid = tune_grid(exp.methods['hybrid'])
    assert grid == [{'parts.1.threshold': 2.0}, {'parts.1.threshold': 4.0}]
    assert with_params(exp.methods['hybrid'], grid[1])['parts'][1]['threshold'] == 4.0

    def broken(edit, match):
        cfg = yaml.safe_load(path.read_text())
        edit(cfg)
        bad = tmp_path / 'bad.yaml'
        bad.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError, match=match):
            load_experiment(bad)

    broken(lambda c: c['methods']['nis'].update(wrong=1), 'unknown keys')
    broken(lambda c: c['methods']['nis'].update(tune={'bogus.x': [1]}), 'cannot tune')
    broken(lambda c: c['data'].update(tune=['data/eval/*.npz']), 'overlap')
    broken(lambda c: c.update(analysis={'unit': 'run'}), 'analysis.unit')


def test_run_experiment_end_to_end(tmp_path):
    from mamba_ekf.experiments import runner
    from mamba_ekf.experiments.analysis import analyze
    from mamba_ekf.experiments.config import load_experiment
    exp = load_experiment(write_experiment(tmp_path))
    out = tmp_path / 'results'
    logs = []
    runner.stage_train(exp, out, None, log=logs.append)
    assert len(list((out / 'models').glob('*.pt'))) == 3 * 2       # 3 models x 2 seeds

    runner.stage_baseline(exp, out, None, log=logs.append)
    hist = json.loads((out / 'models' / 'history_baseline.json').read_text())
    assert len(hist) == 3 * 2
    assert all(np.isfinite([h['net'], *h['linear'].values()]).all() and h['rows'] > 0
               for h in hist.values())

    with pytest.raises(SystemExit, match='tune stage'):
        runner.stage_eval(exp, out, None, n_jobs=1, log=logs.append)
    untuned_hash = exp.method_hash('mamba')
    runner.stage_tune(exp, out, None, n_jobs=2, log=logs.append)
    assert set(exp.tuned) == {'nis', 'iae', 'gru', 'mamba', 'hybrid'}
    assert exp.tuned['mamba']['monitor.threshold'] in (2.0, 4.0)
    assert exp.method_hash('mamba') != untuned_hash
    tuning = json.loads(next((out / 'tuning').glob('mamba_*.json')).read_text())
    best = min(tuning['candidates'], key=lambda c: c['objective'])
    assert tuning['best'] == best['params'] and best['n'] == 1 + 2 * 1   # tune episodes

    runner.stage_eval(exp, out, None, n_jobs=2, log=logs.append)
    n_eps = 2 * (1 + 2 * 2)                       # 2 recordings x (clean + 2 scenarios x 2)
    n_runs = (6 + 5 * 2) * n_eps                  # non-learned + learned x seeds
    assert len(list((out / 'runs').glob('*.json'))) == n_runs
    runner.stage_eval(exp, out, None, n_jobs=2, log=logs.append)
    assert logs[-1] == '[eval] all runs cached'
    runner.stage_latency(exp, out, None, iters=20, log=logs.append)
    analyze(exp, out, log=logs.append)

    adir = out / 'analysis'
    for f in ('report.md', 'summary.csv', 'significance.csv', 'runs.csv', 'events.csv',
              'tables/comparison_rmse.tex', 'tables/comparison_overview.tex',
              'tables/ablation_rmse.tex', 'figures/comparison_rmse.pdf',
              'figures/context_sweep.png', 'figures/comparison_cost.png'):
        assert (adir / f).exists(), f
    import pandas as pd
    sig = pd.read_csv(adir / 'significance.csv')
    assert {'p', 'p_holm', 'effect_rb', 'win_rate', 'testable', 'unit'} <= set(sig.columns)
    assert set(sig[sig.study == 'comparison'].method) == {
        'fixed', 'robust', 'nis', 'iae', 'sage_husa', 'gru', 'hybrid', 'oracle'}
    assert (sig.unit == 'recording').all() and not sig.testable.any()   # only 2 recordings
    summary = pd.read_csv(adir / 'summary.csv')
    row = summary[(summary.study == 'comparison') & (summary.method == 'mamba')
                  & (summary.metric == 'rmse_pos') & (summary.scenario == 'all')].iloc[0]
    assert row.n == 2 and row.n_episodes == 8                 # recordings, not episodes
    assert row.ci_lo <= row['mean'] <= row.ci_hi and np.isfinite(row.seed_std)
    assert np.isnan(summary[(summary.method == 'fixed')].seed_std).all()
    report = (adir / 'report.md').read_text()
    assert 'Skill, history' in report and (adir / 'tables/training.tex').exists()
    assert 'Statistical unit:** recording' in report and 'smallest attainable' in report
    assert 'Tuning:**' in report and 'recovery time' in report
    tex = (adir / 'tables/comparison_rmse.tex').read_text()
    assert r'\toprule' in tex and 'Mamba (ours)' in tex and 'over 2 recordings' in tex
    run = json.loads(next((out / 'runs').glob(f'{exp.method_hash("mamba")}_s0_*slip_0.json'))
                     .read_text())
    assert run['scenario'] == 'slip' and run['metrics']['n_events'] == 1


def test_paper_config_resolves(tmp_path):
    """The shipped experiments/paper.yaml must stay valid."""
    from pathlib import Path

    from mamba_ekf.experiments.config import load_experiment, tune_grid
    paper = Path(__file__).resolve().parents[3] / 'experiments' / 'paper.yaml'
    if not paper.exists():
        pytest.skip('experiments/paper.yaml not found (installed without source tree)')
    cfg = yaml.safe_load(paper.read_text())
    for split in ('train', 'tune', 'eval'):
        (tmp_path / split).mkdir()
        (tmp_path / f'{split}/x.npz').touch()
    cfg['data'] = {s: [f'{s}/*.npz'] for s in ('train', 'tune', 'eval')}
    (tmp_path / 'paper.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True))
    exp = load_experiment(tmp_path / 'paper.yaml')
    assert {'comparison', 'ablation', 'context_length'} <= set(exp.studies)
    assert 'sage_husa' in exp.studies['comparison'].methods
    assert exp.models['mamba_w25']['window'] == 25
    assert exp.models['mamba_d32']['model']['d_state'] == 16      # inherited from base
    # every adaptive comparison method is tuned; learned ones share one grid
    for name in exp.studies['comparison'].methods:
        if name != 'fixed':
            assert tune_grid(exp.methods[name]), name
    assert exp.methods['mamba']['tune'] == exp.methods['gru']['tune']
    # identical definitions share one hash (and therefore one set of cached runs)
    assert exp.method_hash('mamba') == exp.method_hash('mamba_w100')
    assert exp.method_hash('mamba') != exp.method_hash('mamba_w25')
    assert exp.method_hash('mamba') != exp.method_hash('mamba_stream')


@pytest.mark.skipif(not __import__('torch').cuda.is_available(), reason='needs CUDA')
def test_gpu_predictions_match_cpu(tmp_path, slipped):
    path = checkpoint(tmp_path)
    feats = slipped.features(20.0)[1]
    cpu = MambaMonitor(path, device='cpu').predict_sequence(feats)
    gpu = MambaMonitor(path, device='cuda').predict_sequence(feats)
    assert np.allclose(cpu, gpu, atol=1e-3, equal_nan=True)
