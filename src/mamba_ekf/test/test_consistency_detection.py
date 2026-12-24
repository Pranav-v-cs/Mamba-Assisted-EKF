"""NEES, datum alignment, threshold-free detection, estimator methods, noise overrides."""

import json

import numpy as np
import pytest
import yaml
from conftest import LAT0, LON0, SLIP_SCENARIO, make_recording

from mamba_ekf.esekf import NoiseParams
from mamba_ekf.evaluation.metrics import (ErrorSeries, auroc, compute_metrics,
                                          detection_curve, error_series, position_nees)
from mamba_ekf.evaluation.replay import replay
from mamba_ekf.experiments.adapters import NISAdapter
from mamba_ekf.experiments.config import load_experiment
from mamba_ekf.experiments.estimators import EpisodeSkipped, trajectory_file
from mamba_ekf.experiments.runner import method_noise, run_episode


def test_position_nees_matches_hand_computation():
    cov = np.array([[[1.0, 0.0], [0.0, 4.0]], [[2.0, 1.0], [1.0, 2.0]]])
    es = ErrorSeries(t=np.arange(2.0), pos=np.zeros(2), yaw=np.zeros(2),
                     est_xy=np.array([[1.0, 2.0], [1.0, 0.0]]), gt_xy=np.zeros((2, 2)),
                     cov_xy=cov)
    # e1 = (1, 2), P = diag(1, 4): 1 + 1 = 2; e2 = (1, 0), P^-1[0, 0] = 2 / 3
    np.testing.assert_allclose(position_nees(es), [2.0, 2.0 / 3.0])


def test_auroc_extremes_and_ties():
    y = np.array([False, False, True, True])
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert auroc(np.array([0.5, 0.5, 0.5, 0.6]), y) == pytest.approx(0.75)
    assert np.isnan(auroc(np.ones(4), y))                  # constant score
    assert np.isnan(auroc(np.array([1.0, 2.0]), np.array([True, True])))


def test_detection_curve_trades_false_alarms_for_detection():
    t = np.arange(0, 100, 0.05)
    score = np.ones_like(t)
    score[(t >= 40) & (t < 50)] = 6.0                      # disturbance
    score[(t >= 10) & (t < 11)] = 2.5                      # nominal blip
    nominal = ~((t >= 40) & (t < 50))
    c = detection_curve(t, score, nominal, [('slip', 40.0, 50.0)], hold=0.5,
                        thresholds=(2.0, 5.0, 10.0))
    assert c['detected'] == [1.0, 1.0, 0.0]
    assert c['false_alarm'][0] > 0 and c['false_alarm'][1] == 0.0
    assert c['delay'][0] == pytest.approx(0.0) and np.isnan(c['delay'][2])


def test_datum_alignment_removes_first_fix_offset():
    rec = make_recording(duration=60.0, seed=3)
    rec.gps_datum = np.array([LAT0, LON0])                 # GT origin of the synthetic world
    res = replay(rec, None, init_from_gt=True)
    origin = error_series(rec, res, 'origin')
    datum = error_series(rec, res, 'datum')
    bias = lambda es: np.linalg.norm((es.est_xy - es.gt_xy).mean(axis=0))
    assert bias(datum) < bias(origin)
    assert np.sqrt(np.mean(datum.pos ** 2)) < np.sqrt(np.mean(origin.pos ** 2))
    with pytest.raises(ValueError):
        error_series(make_recording(duration=10.0), res, 'datum')   # no datum recorded


def test_metrics_report_consistency_and_detection():
    rec = make_recording(scenario=SLIP_SCENARIO, name='slip')
    rec.gps_datum = np.array([LAT0, LON0])
    fixed = compute_metrics(rec, replay(rec, None, init_from_gt=True))
    nis = compute_metrics(rec, replay(rec, NISAdapter(), init_from_gt=True))
    for m in (fixed, nis):
        assert np.isfinite(m.nees_pos) and 0.0 <= m.nees_cov95 <= 1.0
        assert np.isfinite(m.rmse_speed)
    assert np.isnan(fixed.auroc) and fixed.roc == {}
    assert 0.0 <= nis.auroc <= 1.0
    assert len(nis.roc['false_alarm']) == len(nis.roc['thresholds'])


def test_outage_drift_only_for_gps_dropouts():
    scen = {'seed': 0, 'events': [{'type': 'gps_dropout', 'start': 20.0, 'duration': 15.0}]}
    rec = make_recording(scenario=scen)
    m = compute_metrics(rec, replay(rec, None, init_from_gt=True))
    assert np.isfinite(m.outage_drift_per_m)
    assert np.isnan(compute_metrics(make_recording(scenario=SLIP_SCENARIO),
                                    replay(make_recording(scenario=SLIP_SCENARIO))
                                    ).outage_drift_per_m)


def test_method_noise_scale_and_overrides():
    base = NoiseParams()
    n = method_noise({'noise_scale': 2.0, 'noise': {'gps_std': 3.0}})
    assert n.gyro_noise == pytest.approx(2 * base.gyro_noise)
    assert n.wheel_v_std == pytest.approx(2 * base.wheel_v_std)
    assert n.gps_std == 3.0
    assert method_noise({}) == base


def _write_traj(path, rec, offset=(0.0, 0.0)):
    with open(path, 'w') as f:
        f.write('t,x,y,yaw\n')
        for t, (x, y, yaw) in zip(rec.gt_t[::10], rec.gt[::10]):
            f.write(f'{t},{x + offset[0]},{y + offset[1]},{yaw}\n')


def test_trajectory_file_estimator(tmp_path):
    rec = make_recording(duration=30.0, name='run_1')
    ep = {'recording': 'run_1', 'scenario': 'clean', 'injection_seed': None}
    _write_traj(tmp_path / 'run_1_clean.csv', rec, offset=(5.0, -3.0))
    res = trajectory_file(rec, ep, False, '{recording}_{scenario}.csv', root=str(tmp_path))
    assert not res.adaptive
    from mamba_ekf.evaluation.metrics import MetricParams
    m_none = compute_metrics(rec, res, MetricParams(align='none'))
    m_se2 = compute_metrics(rec, res, MetricParams(align='se2'))
    assert m_none.rmse_pos == pytest.approx(np.hypot(5.0, 3.0), rel=1e-3)
    assert m_se2.rmse_pos < 0.05                           # SLAM-style alignment
    assert np.isnan(m_se2.nees_pos) and np.isnan(m_se2.false_alarm_rate)
    with pytest.raises(EpisodeSkipped):
        trajectory_file(rec, {**ep, 'scenario': 'wheel_slip'}, False,
                        '{recording}_{scenario}.csv', root=str(tmp_path))


def test_run_episode_estimator_and_skips(tmp_path):
    rec = make_recording(duration=30.0, name='run_1')
    rec.save(tmp_path / 'run_1.npz')
    _write_traj(tmp_path / 'run_1_clean.csv', rec)
    spec = {'type': 'estimator', 'estimator': 'trajectory_file',
            'params': {'path': '{recording}_{scenario}.csv'}, 'metrics': {'align': 'none'}}
    job = {'spec': spec, 'model_paths': {}, 'meta': {'key': 'k'}}
    eps = [{'id': f'run_1|{s}|-', 'path': str(tmp_path / 'run_1.npz'), 'recording': 'run_1',
            'scenario': s, 'injection_seed': None} for s in ('clean', 'recorded')]
    ok = run_episode(eps[0], [job], {}, False, [str(tmp_path)])[0]
    skipped = run_episode(eps[1], [job], {}, False, [str(tmp_path)])[0]
    assert ok['status'] == 'ok' and ok['metrics']['rmse_pos'] < 1e-2   # interpolation only
    assert skipped['status'] == 'skipped'
    json.dumps(ok)                                          # storable


def test_config_accepts_estimator_noise_and_metrics(tmp_path):
    cfg = {'name': 't', 'data': {'eval': []},
           'methods': {
               'slam': {'type': 'estimator', 'estimator': 'trajectory_file',
                        'params': {'path': 'x.csv'}, 'metrics': {'align': 'se2'}},
               'detuned': {'type': 'fixed', 'noise_scale': 0.5, 'noise': {'gps_std': 2.0}}},
           'studies': {'s': {'methods': ['slam', 'detuned']}}}
    p = tmp_path / 'e.yaml'
    p.write_text(yaml.safe_dump(cfg))
    exp = load_experiment(str(p))
    assert exp.method_hash('slam') != exp.method_hash('detuned')
    for bad in ({'type': 'fixed', 'noise': {'nope': 1}},
                {'type': 'fixed', 'metrics': {'nope': 1}},
                {'type': 'estimator'}):
        cfg['methods']['bad'] = bad
        p.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError):
            load_experiment(str(p))


def test_rtk_fixes_follow_ground_truth_and_multipath():
    from mamba_ekf.experiments.estimators import rtk_esekf, rtk_fixes
    scen = {'seed': 0, 'events': [{'type': 'gps_noise', 'start': 20.0, 'duration': 10.0}]}
    rec = make_recording(duration=60.0, scenario=scen)
    with pytest.raises(ValueError):
        rtk_fixes(rec)                                      # needs the datum
    rec.gps_datum = np.array([LAT0, LON0])
    lat, lon, std, fix = rtk_fixes(rec, seed=0)
    during = (rec.gps_t >= 20.0) & (rec.gps_t < 30.0)
    assert not fix[during].any() and fix[~during].mean() > 0.5
    res = rtk_esekf(rec, {'recording': 'r', 'injection_seed': 0}, True)
    from mamba_ekf.evaluation.metrics import MetricParams
    rtk_err = compute_metrics(rec, res, MetricParams(align='datum')).rmse_pos
    gnss_err = compute_metrics(rec, replay(rec, None, init_from_gt=True),
                               MetricParams(align='datum')).rmse_pos
    assert rtk_err < gnss_err


@pytest.mark.parametrize('mode', ['isam2', 'batch'])
def test_factor_graph_tracks_ground_truth(mode):
    pytest.importorskip('gtsam')
    from mamba_ekf.evaluation.metrics import MetricParams
    from mamba_ekf.experiments.factor_graph import factor_graph
    rec = make_recording(duration=30.0, seed=2)
    rec.gps_datum = np.array([LAT0, LON0])
    res = factor_graph(rec, {'recording': 'r'}, True, mode=mode, dt=0.2)
    m = compute_metrics(rec, res, MetricParams(align='datum'))
    assert m.rmse_pos < 1.0 and np.isfinite(m.nees_pos)


def test_select_runs_nested_subsets():
    from mamba_ekf.training.train import select_runs
    data = [f'r{i}.npz' for i in range(8)]
    sets = [select_runs(data, n) for n in (1, 2, 4, 8)]
    for small, big in zip(sets, sets[1:]):
        assert set(small) <= set(big)
    assert sorted(sets[-1]) == sorted(data) and select_runs(data, 0) == data
    with pytest.raises(ValueError):
        select_runs(data, 9)


def test_severity_sweeps_resolve_and_inject(tmp_path):
    from mamba_ekf.experiments.config import resolve_sweeps
    from mamba_ekf.experiments.runner import load_episode, sweep_episodes
    sw = resolve_sweeps({'slip': {'values': [1.5, 3.0], 'template': {'events': [
        {'type': 'wheel_slip', 'start': 10.0, 'duration': 5.0, 'v_factor': '{value}'}]}}})
    assert sw['slip']['specs'][3.0]['events'][0]['v_factor'] == 3.0
    with pytest.raises(ValueError):
        resolve_sweeps({'bad': {'values': [1], 'template': {'events': []}}})
    rec = make_recording(duration=30.0, name='run_1')
    rec.save(tmp_path / 'run_1.npz')

    class Exp:
        sweeps = sw
        eval_data = [str(tmp_path / 'run_1.npz')]
    eps = sweep_episodes(Exp, ['slip'])
    assert [e['scenario'] for e in eps] == ['slip@1.5', 'slip@3.0']
    hi = load_episode(eps[1], [str(tmp_path)])
    lo = load_episode(eps[0], [str(tmp_path)])
    w = (hi.wheel_t >= 11) & (hi.wheel_t < 14)
    assert np.mean(hi.wheel[w, 0]) > 1.8 * np.mean(lo.wheel[w, 0]) / 1.5 * 1.0
