import numpy as np
import pytest

from mamba_ekf.evaluation.metrics import compute_metrics, error_series, recovery_time
from mamba_ekf.evaluation.replay import replay
from mamba_ekf.features import FEATURES, TARGETS
from mamba_ekf.models import MambaDynamics, save_checkpoint
from mamba_ekf.monitor import MambaMonitor, MonitorParams


def test_recovery_time():
    t = np.arange(0, 20, 0.1)
    err = np.where((t > 5) & (t < 12), 3.0, 0.2)
    assert recovery_time(t, err, end=10.0, threshold=0.5, hold=1.0) == pytest.approx(2.0, abs=0.11)
    assert recovery_time(t, err, end=13.0, threshold=0.5, hold=1.0) == pytest.approx(0.0)
    assert np.isnan(recovery_time(t, np.full_like(t, 3.0), 10.0, 0.5, 1.0))


def test_baseline_replay_tracks_ground_truth(nominal_recording):
    res = replay(nominal_recording, init_from_gt=True)
    m = compute_metrics(nominal_recording, res)
    assert m.rmse_pos < 1.0
    assert m.rmse_yaw_deg < 10.0
    assert m.events == []
    assert np.isnan(m.false_alarm_rate)          # no monitor in the baseline


def test_alignment_modes_agree_when_frames_match(nominal_recording):
    res = replay(nominal_recording, init_from_gt=True)
    origin = error_series(nominal_recording, res, 'origin').pos
    se2 = error_series(nominal_recording, res, 'se2').pos
    assert abs(np.sqrt(np.mean(origin ** 2)) - np.sqrt(np.mean(se2 ** 2))) < 0.3


def test_slip_event_metrics(slip_recording):
    m = compute_metrics(slip_recording, replay(slip_recording, init_from_gt=True))
    [event] = m.events
    assert event.name == 'wheel_slip'
    assert (event.start, event.end) == pytest.approx((20.0, 28.0))
    assert event.peak_error > m.nominal_rmse_pos
    assert np.isnan(event.detection_latency)


@pytest.mark.parametrize('mode', ['window', 'stream'])
def test_adaptive_replay_runs_with_monitor(tmp_path, slip_recording, mode):
    path = tmp_path / 'model.pt'
    model = MambaDynamics(len(FEATURES), len(TARGETS), d_model=16, n_layers=1, backend='ref')
    save_checkpoint(path, model, np.zeros(len(FEATURES)), np.ones(len(FEATURES)),
                    np.ones(len(TARGETS)), extra={'rate_hz': 20.0})
    monitor = MambaMonitor(str(path), MonitorParams(window=20, mode=mode), device='cpu')
    res = replay(slip_recording, monitor, init_from_gt=True)
    assert len(res.tick_t) == pytest.approx(20.0 * 60.0, rel=0.02)
    assert np.isnan(res.mismatch[:20]).all() and np.isfinite(res.mismatch[25:]).all()
    m = compute_metrics(slip_recording, res)
    assert np.isfinite(m.latency_p95_ms) and np.isfinite(m.false_alarm_rate)


def test_recording_level_statistics():
    """Episodes from one recording are averaged before testing (no pseudo-replication)."""
    import pandas as pd

    from mamba_ekf.experiments.analysis import min_attainable_p, paired_tests, summarize
    from mamba_ekf.experiments.config import AnalysisParams, Study
    rows = []
    for rec in range(8):
        for seed in range(5):                    # 5 injection seeds per recording
            for method, offset in (('ref', 0.0), ('worse', 0.5)):
                rows.append({'method': method, 'label': method, 'episode': f'r{rec}|s|{seed}',
                             'recording': f'r{rec}', 'scenario': 's', 'injection_seed': seed,
                             'train_seed': None, 'rmse_pos': 1.0 + offset + 0.01 * seed})
    runs = pd.DataFrame(rows)
    study = Study('demo', ['ref', 'worse'], reference='ref')
    by_rec = summarize(runs, runs, study, ['s'], AnalysisParams(unit='recording'))
    by_ep = summarize(runs, runs, study, ['s'], AnalysisParams(unit='episode'))
    pick = lambda df: df[(df.method == 'worse') & (df.metric == 'rmse_pos')].iloc[0]
    assert pick(by_rec).n == 8 and pick(by_rec).n_episodes == 40 and pick(by_ep).n == 40
    tests = paired_tests(runs, study, ['s'], AnalysisParams(unit='recording'))
    t = tests[tests.metric == 'rmse_pos'].iloc[0]
    assert t.n == 8 and t.testable and t.significant and t.win_rate == 0.0
    assert min_attainable_p(5) > 0.05 > min_attainable_p(6)
