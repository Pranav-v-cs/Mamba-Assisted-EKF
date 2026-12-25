"""GPS cross-check: features, verdicts, and the GPS tasks end to end."""
import numpy as np
import pytest
import torch

from mamba_ekf.experiments.adapters import CombinedAdapter, LearnedAdapter, NISAdapter
from mamba_ekf.features import FEATURES, FEATURES_GPS, GPS_FEATURES, TASKS, gps_distances
from mamba_ekf.geo import EARTH_RADIUS
from mamba_ekf.gps_check import GpsCheck, GpsCheckParams
from mamba_ekf.models import build_model, save_checkpoint
from mamba_ekf.monitor import MambaMonitor
from mamba_ekf.monitor_meta import CachedMonitor, MonitorMeta
from mamba_ekf.recording import Recording
from mamba_ekf.evaluation.replay import MonitorAdapter, replay
from mamba_ekf.training.train import TrainConfig, train_model


def straight_run(duration=60.0, v=1.0, gps_shift=None, outage=None, name='run_1'):
    """Constant-speed driving east; optional GPS shift (start, end, metres north)."""
    imu_t, wheel_t = np.arange(0, duration, 0.01), np.arange(0, duration, 0.1)
    gps_t = np.arange(0.0, duration, 1.0)
    east, north = v * gps_t, np.random.default_rng(0).normal(0, 0.3, len(gps_t))
    if gps_shift:
        north = north + gps_shift[2] * ((gps_t >= gps_shift[0]) & (gps_t < gps_shift[1]))
    keep = np.ones(len(gps_t), bool) if outage is None else \
        ~((gps_t >= outage[0]) & (gps_t < outage[1]))
    gps = np.degrees(np.column_stack([north, east]) / EARTH_RADIUS)
    wheel = np.column_stack([np.full(len(wheel_t), v), np.zeros(len(wheel_t))])
    noise = np.random.default_rng(1).normal(0, 0.01, (len(imu_t), 2))
    return Recording(imu_t=imu_t, imu=noise, wheel_t=wheel_t, wheel=wheel,
                     gps_t=gps_t[keep], gps=gps[keep], cmd_t=wheel_t, cmd=wheel.copy(),
                     gt_t=wheel_t, gt=np.column_stack([v * wheel_t, 0 * wheel_t, 0 * wheel_t]),
                     name=name)


def test_gps_distances():
    t = np.array([0.0, 1.0, 2.02, 3.0, 4.0, 5.0, 20.0])
    d = gps_distances(t, np.column_stack([1.5 * t, 0 * t]))
    assert np.isnan(d[:2, 0]).all() and np.isnan(d[:4, 1]).all()
    assert np.allclose(d[2:6, 0], 3.0) and np.allclose(d[4:6, 1], 6.0)
    assert np.isnan(d[6]).all()                        # the previous fix is too old


def test_gps_layout_extends_the_base_layout():
    rec = straight_run(outage=(20.0, 30.0))
    t0, base = rec.features(20.0)
    t1, full = rec.features(20.0, FEATURES_GPS)
    assert np.array_equal(t0, t1) and np.array_equal(base, full[:, :len(FEATURES)])
    step = full[:, FEATURES_GPS.index('gps_step')]
    assert np.isnan(step[(t1 > 21.1) & (t1 < 30.0)]).all()
    assert np.isfinite(step[(t1 > 5) & (t1 < 20)]).all()
    # causal: what is known at t does not depend on later fixes
    early = straight_run(duration=40.0).features(20.0, FEATURES_GPS)[1]
    late = straight_run(duration=40.0, gps_shift=(30.0, 40.0, 50.0)).features(
        20.0, FEATURES_GPS)[1]
    n = np.searchsorted(t1, 29.9)
    assert np.array_equal(early[:n], late[:n], equal_nan=True)


@pytest.mark.parametrize('name', ['consistency', 'consistency_nocmd'])
def test_gps_tasks_add_one_head_that_never_sees_gps(name):
    base, task = TASKS[name], TASKS[name.replace('consistency', 'consistency_gps')]
    assert task.heads[:-1] == base.heads and task.groups == base.groups
    assert task.heads[-1].targets == GPS_FEATURES
    assert not any(f in GPS_FEATURES for h in task.heads for f in h.inputs)
    assert not any(f.startswith('cmd') for f in task.heads[-1].inputs) or name == 'consistency'


def run_check(steps, tracks, nis, **kw):
    c, out = GpsCheck(GpsCheckParams(**kw)), []
    for i, (s, k, n) in enumerate(zip(steps, tracks, nis)):
        c.on_fix(float(i), s, k, n)
        out.append((c.suspect, c.gps_scale, c.wheel_scale))
    return out


def test_gps_jump_is_held_until_the_filter_agrees():
    n = 25
    steps, nis = np.zeros(n), np.full(n, 1.0)
    steps[5:7], nis[5:15] = 8.0, 100.0                 # jump at 5, back at 15
    steps[15:17] = 8.0
    out = run_check(steps, np.zeros(n), nis)
    suspect = [o[0] for o in out]
    assert not any(suspect[:5]) and all(suspect[5:18]) and not any(suspect[20:])
    assert out[10][1] == pytest.approx(1 + 64 - 12) and out[-1][1] == 1.0
    assert all(o[2] == 1.0 for o in out)               # the wheels are never blamed
    # without agreement the verdict expires
    out = run_check(steps[:12].tolist() + [0.0] * 40, np.zeros(52), np.full(52, 100.0), hold=20)
    assert out[25][0] and not out[30][0]


def test_disagreement_without_a_jump_blames_the_wheels():
    n = 20
    tracks = np.r_[np.zeros(5), np.full(n - 5, 4.0)]
    out = run_check(np.ones(n), tracks, np.full(n, 1.0))
    assert not any(o[0] for o in out) and out[-1][2] > 5.0
    nan = np.full(n, np.nan)
    assert all(o == (False, 1.0, 1.0) for o in run_check(nan, nan, [None] * n))


def gps_checkpoint(tmp_path, v=1.0):
    """An untrained model whose output layer is replaced so it predicts exactly the
    channel means, set here to constant driving at ``v``."""
    task = TASKS['consistency_gps']
    torch.manual_seed(0)
    model = build_model('linear', len(FEATURES_GPS), len(task.targets), backend='ref', lags=2,
                        heads=[{'n_out': len(h.targets), 'input_mask': m}
                               for h, m in zip(task.heads, task.head_masks())])
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    mean = np.array([v, 0, 0, 0, v, 0, 2 * v, 4 * v])
    path = tmp_path / 'gps.pt'
    save_checkpoint(path, model, mean, np.ones(8), np.array([.1, .1, .1, .5, .5]),
                    extra={'rate_hz': 20.0, 'window': 10, 'task': task.name,
                           'targets': list(task.targets), 'horizon': 0})
    return str(path)


def test_adapter_blames_gps_for_a_shift_and_cached_monitor_agrees(tmp_path):
    rec = straight_run(gps_shift=(20.0, 30.0, 15.0))
    ckpt = gps_checkpoint(tmp_path)
    adapter = LearnedAdapter(ckpt)
    res = replay(rec, adapter, init_from_gt=True)
    wheel, gps = res.scales[:, 1], res.scales[:, 2]
    t = res.tick_t
    assert (gps[(t > 20.2) & (t < 30)] > 10).all()
    assert (gps[(t < 19.9) | (t > 40)] == 1.0).all() and (wheel == 1.0).all()
    assert np.isfinite(res.mismatch[t > 1]).all()

    full = MambaMonitor(ckpt, device='cpu')
    full.meta().save(tmp_path / 'meta.json')
    light = CachedMonitor(MonitorMeta.load(tmp_path / 'meta.json'))
    np.save(tmp_path / 'p.npy', full.predict_sequence(rec.features(20.0, FEATURES_GPS)[1]))
    cached = LearnedAdapter(None, monitor=light)
    cached.cache_file = tmp_path / 'p.npy'
    assert np.array_equal(replay(rec, cached, init_from_gt=True).scales, res.scales)

    # restricted to the wheel group, GPS is left alone; parts of a hybrid share features
    only = replay(rec, LearnedAdapter(ckpt, groups=['r_wheel_scale']), init_from_gt=True)
    assert (only.scales[:, 2] == 1.0).all()
    both = replay(rec, CombinedAdapter([LearnedAdapter(ckpt), NISAdapter(['gps'])]),
                  init_from_gt=True)
    assert (both.scales[:, 2] >= gps - 1e-9).all()
    with pytest.raises(ValueError, match='filter feedback'):
        MonitorAdapter(full)


def test_training_a_gps_task(tmp_path):
    paths = []
    for i in range(2):
        rec = straight_run(duration=80.0, v=0.8 + 0.4 * i, outage=(30.0, 36.0), name=f'run_{i}')
        paths.append(str(tmp_path / f'run_{i}.npz'))
        rec.save(paths[-1], rate_hz=20.0)
    cfg = TrainConfig(task='consistency_gps', arch='gru', model={'d_model': 8, 'n_layers': 1},
                      window=20, stride=20, epochs=2, batch_size=16, device='cpu')
    out = str(tmp_path / 'm.pt')
    summary = train_model(paths, cfg, out, log=lambda *_: None)
    assert np.isfinite(summary['val_mse']) and set(GPS_FEATURES) <= set(
        summary['val_mse_per_target'])
    mon = MambaMonitor(out, device='cpu')
    pred = mon.predict_sequence(rec.features(20.0, FEATURES_GPS)[1])
    assert np.isfinite(pred[19:]).all()                # also while GPS is out


def test_rosario_gps_noise():
    from mamba_ekf.sim_gps import ROSARIO_GPS_EXTRA_STD, rosario_gps
    t = np.arange(0, 2000, 0.1)
    out = rosario_gps({'gps_t': t, 'gps': np.zeros((len(t), 2)) + [10.0, 20.0],
                       'gps_status': np.zeros(len(t))}, 'run_7')
    assert len(out['gps_t']) == len(out['gps_status']) == 2000
    err = np.radians(out['gps'] - [10.0, 20.0]) * EARTH_RADIUS * [1, np.cos(np.radians(10))]
    assert np.allclose(err.std(axis=0), ROSARIO_GPS_EXTRA_STD, rtol=0.05)
