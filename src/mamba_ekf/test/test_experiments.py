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
                                       ('gru', 'stream'), ('tcn', 'window'),
                                       ('linear', 'window'), ('linear', 'stream')])
def test_offline_learned_adapter_matches_live_monitor(tmp_path, slipped, arch, mode):
    path = checkpoint(tmp_path, arch)
    live = replay(slipped, MambaMonitor(path, MonitorParams(mode=mode), device='cpu'),
                  init_from_gt=True)
    offline = replay(slipped, LearnedAdapter(path, MonitorParams(mode=mode)), init_from_gt=True)
    assert np.allclose(live.scales, offline.scales, rtol=1e-3, atol=1e-3)
    assert np.allclose(live.state, offline.state, atol=1e-4)


def test_linear_fir_trains_through_normal_path(tmp_path, slipped):
    """The 'linear' arch trains with train_model and runs in both monitor modes."""
    from mamba_ekf.training.train import TrainConfig, train_model
    paths = []
    for i in range(2):
        p = tmp_path / f'r{i}.npz'
        make_recording(duration=40.0, seed=40 + i, name=f'r{i}').save(p, rate_hz=20.0)
        paths.append(str(p))
    out = tmp_path / 'linear.pt'
    summary = train_model(paths, TrainConfig(arch='linear', model={'lags': 5}, window=20,
                                             stride=10, epochs=2, device='cpu'),
                          str(out), log=lambda *_: None)
    assert summary['params'] == 2 * (6 * 5) + 2 + (6 * 5) + 1      # two FIR heads
    feats = slipped.features(20.0)[1]
    win = MambaMonitor(str(out), MonitorParams(mode='window'), device='cpu')
    stream = MambaMonitor(str(out), MonitorParams(mode='stream'), device='cpu')
    assert np.allclose(win.predict_sequence(feats), stream.predict_sequence(feats),
                       atol=1e-4, equal_nan=True)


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
    for h in hist.values():                       # per validation segment, recording order
        per = h['per_recording']
        assert per['recordings'] == ['train0', 'train1'] and per['lags'] == 20
        assert len(per['net']) == len(per['linear']) == 2
        assert np.isfinite(per['net'] + per['linear']).all()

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
    assert 'Prediction significance' in report
    ptex = (adir / 'tables/prediction_significance.tex').read_text()
    assert 'come from the training recordings' in ptex and 'Linear+hist.' in ptex
    assert 'Statistical unit:** recording' in report and 'smallest attainable' in report
    assert 'Tuning:**' in report and 'recovery time' in report
    tex = (adir / 'tables/comparison_rmse.tex').read_text()
    assert r'\toprule' in tex and 'Mamba (ours)' in tex and 'over 2 recordings' in tex
    run = json.loads(next((out / 'runs').glob(f'{exp.method_hash("mamba")}_s0_*slip_0.json'))
                     .read_text())
    assert run['scenario'] == 'slip' and run['metrics']['n_events'] == 1

    # worked example: one eval recording + the bundled wheel_slip scenario, replayed with
    # the runner's adapters and the trained (tuned) checkpoints
    from mamba_ekf.experiments.worked_example import worked_example
    paths = worked_example(out, config=str(tmp_path / 'exp.yaml'), recording='eval1',
                           scenario='wheel_slip', injection_seed=0,
                           methods=['fixed', 'nis', 'mamba', 'hybrid'], log=logs.append)
    assert [p.name for p in paths] == ['worked_example_eval1_wheel_slip_s0.pdf',
                                       'worked_example_eval1_wheel_slip_s0.png']
    assert all(p.exists() and p.parent == adir / 'figures' for p in paths)
    assert any('Mamba (ours): position RMSE' in line for line in logs)
    with pytest.raises(SystemExit, match='not in data.eval'):
        worked_example(out, config=str(tmp_path / 'exp.yaml'), recording='train0')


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
    cfg['filter_config'] = str((paper.parent / cfg['filter_config']).resolve())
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
    assert exp.models['linear']['arch'] == 'linear' and 'linear' in exp.studies['comparison'].methods
    assert exp.methods['linear']['tune'] == exp.methods['mamba']['tune']
    assert exp.tuning.max_false_alarm == 0.05
    assert len(tune_grid(exp.methods['nis'])) == 6 * 5 * 3 and 'ewma_alpha' in exp.methods['nis']['tune']
    assert 'long_memory' in exp.scenarios
    assert exp.filter['path'].endswith('config/localization.yaml')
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


def test_prediction_significance_pairs_recordings(tmp_path):
    """Per-recording MSEs (mean over seeds) -> pairwise Wilcoxon + Holm, wins out of N."""
    from mamba_ekf.experiments.analysis import (prediction_significance,
                                                write_prediction_significance)
    from mamba_ekf.experiments.config import load_experiment
    exp = load_experiment(write_experiment(tmp_path))
    out = tmp_path / 'results'
    (out / 'models').mkdir(parents=True)
    recs = [f'r{i}' for i in range(10)]
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 1.0, 10)
    table = {}
    for seed in (0, 1):
        for model, factor in (('mamba', 0.5), ('gru', 1.0)):   # mamba clearly better
            table[f'{model}_{exp.model_hash(model)}_s{seed}.pt'] = {'per_recording': {
                'recordings': recs, 'lags': 20,
                'net': list(base * factor + 0.01 * seed), 'linear': list(base * 0.9)}}
    table['stale_hash_s0.pt'] = {'per_recording': {'recordings': recs, 'lags': 20,
                                                    'net': [9.0] * 10, 'linear': [9.0] * 10}}
    (out / 'models' / 'history_baseline.json').write_text(json.dumps(table))
    summary, tests = prediction_significance(exp, out)
    assert list(summary.model) == ['gru', 'mamba']             # comparison-study order
    assert summary.set_index('model').loc['mamba', 'mse_mean'] == pytest.approx(
        (base * 0.5 + 0.005).mean())
    pair = tests[(tests.model == 'gru') & (tests.other == 'mamba')].iloc[0]
    assert pair.n == 10 and pair.wins == 0 and pair.losses == 10
    assert pair.p == pytest.approx(2 / 2 ** 10) and pair.significant
    assert len(tests) == 1 + 2 and (tests.p_holm >= tests.p).all()
    vs_lin = tests[(tests.model == 'mamba') & tests.other.str.startswith('linear')].iloc[0]
    assert vs_lin.wins == 10
    md = write_prediction_significance(summary, tests, tmp_path, alpha=0.05)
    assert '| mamba |' in md and '10/10 †' in md and '0/10 ‡' in md
    assert 'come from the training recordings' in (tmp_path /
                                                    'prediction_significance.tex').read_text()


def test_tuning_falls_back_when_no_candidate_meets_the_cap(tmp_path):
    import pandas as pd

    from mamba_ekf.experiments import runner
    from mamba_ekf.experiments.analysis import _protocol_note
    from mamba_ekf.experiments.config import load_experiment
    path = write_experiment(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg['tuning']['max_false_alarm'] = -1.0          # unreachable
    cfg['studies'] = {'nis_only': {'methods': ['fixed', 'nis']}}
    path.write_text(yaml.safe_dump(cfg))
    exp = load_experiment(path)
    logs = []
    runner.stage_tune(exp, tmp_path / 'results', None, n_jobs=1, log=logs.append)
    assert any('WARNING nis' in line and 'lowest false-alarm' in line for line in logs)
    result = json.loads(next((tmp_path / 'results/tuning').glob('nis_*.json')).read_text())
    assert result['constraint_met'] is False
    quietest = min(result['candidates'], key=lambda c: (c['false_alarm'], c['objective']))
    assert result['best'] == quietest['params']
    assert exp.tuning_unmet == ['nis']
    runs = pd.DataFrame([{'episode': 'a|clean|-', 'recording': 'a', 'scenario': 'clean'}])
    note = _protocol_note(exp, runs)
    assert 'no candidate met the false-alarm cap' in note and 'constraint_met: false' in note


def test_offline_filter_settings_come_from_localization_yaml(tmp_path):
    """Live (esekf_node parameters) and offline replay use the same noise / gating."""
    from dataclasses import fields as dc_fields

    from mamba_ekf.esekf import NoiseParams
    from mamba_ekf.experiments import runner
    from mamba_ekf.experiments.config import (FILTER_CONFIG, load_experiment,
                                              load_filter_config)
    node = yaml.safe_load(FILTER_CONFIG.read_text())['esekf_node']['ros__parameters']
    exp = load_experiment(write_experiment(tmp_path))         # no filter_config: default
    assert exp.filter['path'] == str(FILTER_CONFIG)
    noise = runner.method_noise({}, exp.filter['noise'])
    loc = runner.method_localizer({}, exp.filter['localizer'])
    for f in dc_fields(NoiseParams):
        assert getattr(noise, f.name) == pytest.approx(node[f.name]), f.name
    for key in ('gps_gate', 'gps_max_rejections', 'gps_relock', 'use_gps_covariance'):
        assert getattr(loc, key) == node[key], key
    # settings equal to the dataclass defaults leave definition hashes (caches) unchanged
    assert (exp.filter_hash_part == {}) == (
        noise == NoiseParams() and runner.method_localizer({}) == loc)

    # a different file changes the filter, the queued jobs and every definition hash
    custom = dict(node, wheel_v_std=0.2, gps_gate=9.0)
    (tmp_path / 'loc.yaml').write_text(yaml.safe_dump(
        {'esekf_node': {'ros__parameters': custom}}))
    cfg = yaml.safe_load((tmp_path / 'exp.yaml').read_text())
    cfg['filter_config'] = 'loc.yaml'
    (tmp_path / 'exp.yaml').write_text(yaml.safe_dump(cfg))
    exp2 = load_experiment(tmp_path / 'exp.yaml')
    assert exp2.filter == load_filter_config(tmp_path / 'loc.yaml')
    assert exp2.filter['noise']['wheel_v_std'] == 0.2
    assert exp2.filter['localizer']['gps_gate'] == 9.0
    assert exp2.method_hash('fixed') != exp.method_hash('fixed')
    spec = {'noise_scale': 2.0, 'localizer': {'gps_gate': 5.0}}
    assert runner.method_noise(spec, exp2.filter['noise']).wheel_v_std == pytest.approx(0.4)
    assert runner.method_localizer(spec, exp2.filter['localizer']).gps_gate == 5.0
    work = {}
    runner._add_jobs(work, tmp_path / 'store', runner.episodes(exp2)[:1],
                     exp2.methods['fixed'], 'h', None, {}, exp2.filter)
    job = next(iter(work.values()))[1][0]
    assert job['filter']['noise']['wheel_v_std'] == 0.2


def test_worked_example_group_scores_match_the_replayed_detector(tmp_path, slipped):
    from mamba_ekf.experiments.worked_example import group_scores
    adapter = CombinedAdapter([LearnedAdapter(checkpoint(tmp_path)), NISAdapter(['gps'])])
    res = replay(slipped, adapter, init_from_gt=True)
    g = group_scores(adapter, len(res.tick_t))
    learned = np.fmax(g['q_scale'], g['r_wheel_scale'])
    ok = np.isfinite(learned)
    assert ok.sum() > 100 and g['_threshold'] == 2.0
    # the combined mismatch is the max over parts; the learned part never exceeds it
    assert np.all(learned[ok] <= res.mismatch[ok] + 1e-9)
    alone = LearnedAdapter(checkpoint(tmp_path))
    res2 = replay(slipped, alone, init_from_gt=True)
    g2 = group_scores(alone, len(res2.tick_t))
    both = np.fmax(g2['q_scale'], g2['r_wheel_scale'])
    fin = np.isfinite(both)
    assert np.allclose(both[fin], res2.mismatch[fin])


def test_pi_bundle_and_standalone_benchmark(tmp_path):
    """Bundle -> unpack elsewhere -> run pi_bench.py with tiny iteration counts -> analysis."""
    import subprocess
    import sys
    import tarfile

    from mamba_ekf.experiments.analysis import write_pi_benchmark
    from mamba_ekf.experiments.config import load_experiment
    from mamba_ekf.experiments.pi_bundle import TOOLS, build_bundle, models_per_arch
    from mamba_ekf.experiments.runner import model_path
    from mamba_ekf.features import TASKS
    if not (TOOLS / 'pi_bench.py').exists():
        pytest.skip('tools/pi_bench not found (installed without source tree)')
    cfg_path = write_experiment(tmp_path)
    exp = load_experiment(cfg_path)
    assert models_per_arch(exp) == {'mamba': 'mamba', 'gru': 'gru'}
    out = tmp_path / 'results'
    task = TASKS['consistency']
    heads = [{'n_out': len(h.targets), 'input_mask': m}
             for h, m in zip(task.heads, task.head_masks())]
    for name in ('mamba', 'gru'):                    # untrained stand-ins, seed 0
        path = model_path(out, exp, name, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        model = build_model(exp.models[name]['arch'], 6, 3, backend='ref', heads=heads,
                            **exp.models[name]['model'])
        save_checkpoint(path, model, np.zeros(6), np.ones(6), np.ones(3),
                        extra={'window': 20, 'rate_hz': 20.0, 'task': 'consistency',
                               'targets': list(task.targets), 'horizon': 0})
    (out / 'config_path.txt').write_text(str(cfg_path))
    manifest = build_bundle(out, tmp_path / 'b.tar.gz', log=lambda *_: None)
    assert [c['model'] for c in manifest['checkpoints']] == ['gru', 'mamba']
    unpack = tmp_path / 'pi'
    unpack.mkdir()
    with tarfile.open(tmp_path / 'b.tar.gz') as tar:
        tar.extractall(unpack, filter='data')
    root = unpack / 'pi_bench'
    names = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    assert {'pi_bench.py', 'README.md', 'manifest.json', 'checkpoints/mamba.pt',
            'checkpoints/gru.pt', 'mamba_ekf/monitor.py', 'mamba_ekf/models/registry.py'} <= names
    assert not any('experiments' in n or 'nodes' in n for n in names)

    # standalone: the bundle's own code, no source tree on the path, mamba_ssm blocked
    env = {k: v for k, v in __import__('os').environ.items() if k != 'PYTHONPATH'}
    block = unpack / 'block'
    block.mkdir()
    (block / 'mamba_ssm.py').write_text('raise ImportError("blocked for the test")\n')
    (block / 'rclpy.py').write_text('raise ImportError("blocked for the test")\n')
    env['PYTHONPATH'] = str(block)
    out_json = tmp_path / 'pi.json'
    proc = subprocess.run(
        [sys.executable, str(root / 'pi_bench.py'), '--quick', '--windows', '25', '50',
         '--threads', '1', '2', '-o', str(out_json)],
        cwd=unpack, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    data = json.loads(out_json.read_text())
    assert data['system']['torch'] and data['cpu_freq'] is not None
    ck = [r for r in data['checkpoints'] if 'skipped' not in r]
    # 2 archs x (window + stream) x 2 thread settings
    assert len(ck) == 8 and {r['mode'] for r in ck} == {'window', 'stream'}
    for r in ck:
        assert r['n'] >= 2 and 0 < r['p50_ms'] <= r['p99_ms'] <= r['max_ms']
        assert r['window'] == 20 and r['backend'] in ('ref', 'torch') and r['peak_rss_mb'] > 0
    sweep = data['sweep']
    assert {(r['arch'], r['window']) for r in sweep} == {
        (a, L) for a in ('gru', 'mamba') for L in (25, 50)}
    assert len(sweep) == 2 * 2 * 2 * 2

    adir = tmp_path / 'analysis'
    (adir / 'figures').mkdir(parents=True)
    (adir / 'tables').mkdir()
    md = write_pi_benchmark(out_json, adir)
    assert 'Embedded latency' in md and '| mamba |' in md
    assert (adir / 'figures/pi_latency_window.pdf').exists()
    assert r'\toprule' in (adir / 'tables/pi_latency.tex').read_text()
    assert write_pi_benchmark(tmp_path / 'missing.json', adir) == ''
