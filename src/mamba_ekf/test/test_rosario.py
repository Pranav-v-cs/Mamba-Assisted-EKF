"""Rosario converter and calibration statistics, on synthetic Rosario-like streams."""

import builtins
import json
import types

import numpy as np
import pytest

from mamba_ekf.datasets import rosario, stats
from mamba_ekf.datasets.rosario import (
    ConversionConfig, RosarioStreams, convert, degrade_gps, from_enu,
    imu_to_base_rotation, natural_slip_labels, planar_imu_series, quat_to_matrix,
    to_enu, wrap)
from mamba_ekf.imu import GRAVITY, planar_imu
from mamba_ekf.recording import Recording

DATUM = (-33.05, -60.62)
LEVER = (1.8, -0.03)
Q_BASE_IMU = (0.84540616, -0.01700844, 0.53350839, 0.01918167)   # calibration01.yaml
SLIP = (60.0, 63.0)
NOFIX = (40.0, 45.0)


def _profile(t):
    """Furrow driving: standstill, straight, 180 deg turn, straight, reverse, stop."""
    v = np.select([t < 3, t < 8, t < 35, t < 45.5, t < 75, t < 79, t < 83, t < 115],
                  [0.0, (t - 3) / 5.0, 1.0, 0.6, 1.0, -0.3, 0.0, 0.8], 0.0)
    w = np.where((t >= 35) & (t < 45.5), np.pi / 10.5, 0.0)
    w = w + np.where((t >= 90) & (t < 110), 0.1 * np.sin(0.5 * (t - 90)), 0.0)
    return v, w


def make_streams(seed=0, duration=120.0, q=Q_BASE_IMU):
    rng = np.random.default_rng(seed)
    dt = 1 / 140
    t = np.arange(0, duration, dt)
    v, w = _profile(t)
    yaw = 0.3 + np.concatenate([[0], np.cumsum(w[:-1] * dt)])
    x = np.concatenate([[0], np.cumsum(v[:-1] * np.cos(yaw[:-1]) * dt)])
    y = np.concatenate([[0], np.cumsum(v[:-1] * np.sin(yaw[:-1]) * dt)])
    a = np.gradient(v, t)
    R = quat_to_matrix(q)
    gyro_b = np.column_stack([rng.normal(0, 0.01, len(t)), rng.normal(0, 0.01, len(t)),
                              w + 0.004 + rng.normal(0, 0.01, len(t))])
    acc_b = np.column_stack([a + rng.normal(0, 0.3, len(t)), v * w + rng.normal(0, 0.3, len(t)),
                             GRAVITY + rng.normal(0, 0.3, len(t))])
    # v_base = R v_imu  ->  v_imu = R^T v_base (row-vector form: v_base @ R)
    gyro, accel = gyro_b @ R, acc_b @ R

    wi = np.arange(0, len(t), 14)                         # 10 Hz
    wheel_v = v[wi] + rng.normal(0, 0.01, len(wi))
    slip = (t[wi] >= SLIP[0]) & (t[wi] < SLIP[1])
    wheel_v[slip] *= 1.6
    wheel = np.column_stack([wheel_v, 1.1 * w[wi] + rng.normal(0, 0.01, len(wi))])

    fi = np.arange(0, len(t), 28)                         # 5 Hz
    ant = np.column_stack([x[fi] + np.cos(yaw[fi]) * LEVER[0] - np.sin(yaw[fi]) * LEVER[1],
                           y[fi] + np.sin(yaw[fi]) * LEVER[0] + np.cos(yaw[fi]) * LEVER[1]])
    ant += rng.normal(0, 0.01, ant.shape)
    status = np.full(len(fi), 2)
    nofix = (t[fi] >= NOFIX[0]) & (t[fi] < NOFIX[1])
    status[nofix] = 0
    ant[nofix] += rng.normal(0, 2.0, (nofix.sum(), 2))
    jump = np.argmin(np.abs(t[fi] - 80.0))
    ant[jump] += [5.0, 0.0]                               # a bad fix still marked RTK
    streams = RosarioStreams(
        imu_t=t, gyro=gyro, accel=accel, wheel_t=t[wi], wheel=wheel, fix_t=t[fi],
        fix=from_enu(ant, DATUM), fix_status=status, imu_quat=np.array(q),
        lever_arm=np.array(LEVER), name='synthetic_rosario')
    truth = {'t': t, 'x': x, 'y': y, 'yaw': yaw, 'v': v, 'w': w, 'a': a}
    return streams, truth


@pytest.fixture(scope='module')
def converted():
    streams, truth = make_streams()
    cfg = ConversionConfig(seed=3)
    return convert(streams, cfg), truth, cfg


# ----------------------------------------------------------------- geometry/IMU
def test_enu_roundtrip():
    xy = np.array([[0.0, 0.0], [120.0, -45.0]])
    ll = from_enu(xy, DATUM)
    assert np.allclose(to_enu(ll[:, 0], ll[:, 1], DATUM), xy, atol=1e-6)


def test_planar_series_matches_planar_imu_for_static_tilt():
    roll, pitch = 0.08, -0.12
    q = np.array([np.sin(roll / 2) * np.cos(pitch / 2), np.cos(roll / 2) * np.sin(pitch / 2),
                  -np.sin(roll / 2) * np.sin(pitch / 2), np.cos(roll / 2) * np.cos(pitch / 2)])
    R = quat_to_matrix(q)                                  # body -> world
    n = 2000
    t = np.arange(n) / 100.0
    accel = np.tile(GRAVITY * R[2], (n, 1))                # static specific force
    gyro = np.tile([0.01, 0.02, 0.3], (n, 1))
    series = planar_imu_series(t, gyro, accel, tau=1.0)
    ns = types.SimpleNamespace
    ref = planar_imu(ns(x=q[0], y=q[1], z=q[2], w=q[3]), ns(x=0.01, y=0.02, z=0.3),
                     ns(x=accel[0, 0], y=accel[0, 1], z=accel[0, 2]))
    assert np.allclose(series[n // 2], ref, atol=1e-6)


# Q_BASE_IMU is nearly a 180 deg turn (R ~ R^T), so the convention check needs another
Q_TILTED = (np.sin(0.9) / np.sqrt(2), np.sin(0.9) / np.sqrt(2), 0.0, np.cos(0.9))


@pytest.mark.parametrize('how', ['tf', 'inverse', 'missing'])
def test_imu_rotation_from_tf_inverse_or_estimate(how):
    streams, _ = make_streams(duration=60.0, q=Q_TILTED)
    q = {'tf': streams.imu_quat, 'missing': None,
         'inverse': streams.imu_quat * [-1, -1, -1, 1]}[how]
    R, used = imu_to_base_rotation(streams.accel, q, streams.imu_t, streams.wheel_t,
                                   streams.wheel[:, 0])
    assert used == {'tf': 'tf', 'inverse': 'tf_inverse', 'missing': 'estimated'}[how]
    R_true = quat_to_matrix(Q_TILTED)
    tol = 1e-9 if how != 'missing' else 0.1
    assert np.allclose(R[2], R_true[2], atol=max(tol, 0.01))      # up axis
    assert np.allclose(R[0], R_true[0], atol=tol)                 # forward axis


def test_converted_imu_is_planar_yaw_rate_and_forward_accel(converted):
    rec, truth, _ = converted
    w = np.interp(rec.imu_t, truth['t'], truth['w'])
    assert abs(np.mean(rec.imu[:, 0] - w) - 0.004) < 0.003       # only the gyro bias left
    a = np.interp(rec.imu_t, truth['t'], truth['a'])
    smooth = np.convolve(rec.imu[:, 1] - a, np.ones(140) / 140, mode='same')
    assert np.median(np.abs(smooth)) < 0.1


# ---------------------------------------------------------------- ground truth
def test_ground_truth_excludes_bad_fixes_and_tracks_base(converted):
    rec, truth, cfg = converted
    assert not np.any((rec.gt_t >= NOFIX[0]) & (rec.gt_t < NOFIX[1]))
    assert cfg.info['jumps_rejected'] >= 1
    assert cfg.info['imu_rotation'] == 'tf'
    x = np.interp(rec.gt_t, truth['t'], truth['x'])
    y = np.interp(rec.gt_t, truth['t'], truth['y'])
    # gt frame: ENU about the first accepted fix, i.e. the antenna at t = 0
    ant0 = np.array([truth['x'][0], truth['y'][0]]) + lever_world(truth['yaw'][0])
    err = np.hypot(rec.gt[:, 0] - (x - ant0[0]), rec.gt[:, 1] - (y - ant0[1]))
    assert np.median(err) < 0.05 and np.percentile(err, 95) < 0.2
    yaw = np.interp(rec.gt_t, truth['t'], truth['yaw'])
    yaw_err = np.abs(wrap(rec.gt[:, 2] - yaw))
    assert np.median(yaw_err) < np.radians(2) and np.percentile(yaw_err, 95) < np.radians(6)
    assert np.all(np.isfinite(rec.gps_datum))


def lever_world(yaw):
    return np.array([np.cos(yaw) * LEVER[0] - np.sin(yaw) * LEVER[1],
                     np.sin(yaw) * LEVER[0] + np.cos(yaw) * LEVER[1]])


def test_degraded_gps_rate_noise_and_seed():
    t = np.arange(0, 600, 0.2)
    xy = np.column_stack([t * 0.5, np.zeros_like(t)])
    a = degrade_gps(t, xy, DATUM, rate=1.0, std=1.5, bias_std=1.0, seed=7)
    b = degrade_gps(t, xy, DATUM, rate=1.0, std=1.5, bias_std=1.0, seed=7)
    c = degrade_gps(t, xy, DATUM, rate=1.0, std=1.5, bias_std=1.0, seed=8)
    assert np.array_equal(a[1], b[1]) and np.abs(a[1] - c[1]).max() > 1e-6
    assert np.allclose(np.diff(a[0]), 1.0)
    err = to_enu(a[1][:, 0], a[1][:, 1], DATUM) - np.column_stack([a[0] * 0.5, 0 * a[0]])
    assert 1.2 < np.std(np.diff(err[:, 0])) / np.sqrt(2) < 1.8      # white part
    assert np.allclose(a[2][0], np.eye(2) * (1.5 ** 2 + 1.0 ** 2))
    assert np.all(a[3] == 0)


def test_degraded_gps_skips_ground_truth_gaps(converted):
    rec, _, _ = converted
    assert not np.any((rec.gps_t > NOFIX[0] + 0.6) & (rec.gps_t < NOFIX[1] - 0.6))
    assert len(rec.gps_t) > 100


# -------------------------------------------------------------- slip / labels
def test_natural_slip_labelled_once(converted):
    rec, _, _ = converted
    intervals = rec.label_intervals()
    slips = [(s, e) for _, s, e in intervals]
    assert any(abs(s - SLIP[0]) < 0.5 and abs(e - SLIP[1]) < 0.5 for s, e in slips), slips
    assert set(rec.event_types().values()) == {'wheel_slip_natural'}
    # nothing labelled during clean driving well away from the slip
    t_clean = np.arange(10, 34, 0.5)
    assert not rec.disturbed_mask(t_clean).any()


def test_slip_labels_need_min_duration_and_ground_truth():
    t = np.arange(0, 10, 0.1)
    v_true = np.ones_like(t)
    wheel = v_true.copy()
    wheel[20:25] = 2.0                                     # 0.4 s: too short
    wheel[50:80] = 2.0                                     # 2.9 s
    v_true[52:55] = np.nan                                 # no gt there: no label
    _, names, kinds = natural_slip_labels(t, wheel, v_true, min_duration=1.0)
    assert not names[20:25].any()
    assert set(names[55:80]) == {'natural_slip_1'} and kinds[60] == 'wheel_slip_natural'


# ------------------------------------------------------------------- commands
def test_cmd_none_saves_raw_streams(tmp_path, converted):
    rec, _, _ = converted
    assert len(rec.cmd_t) == 0
    with pytest.raises(ValueError):
        rec.features(20.0)
    rec.save(tmp_path / 'r.npz')
    back = Recording.load(tmp_path / 'r.npz')
    assert np.allclose(back.gt, rec.gt) and back.label_intervals() == rec.label_intervals()


@pytest.mark.parametrize('source', ['wheel', 'gt'])
def test_pseudo_commands_allow_features(tmp_path, source):
    streams, _ = make_streams(duration=40.0)
    rec = convert(streams, ConversionConfig(cmd_source=source))
    assert len(rec.cmd_t) > 100 and np.all(np.isfinite(rec.cmd))
    rec.save(tmp_path / 'r.npz', rate_hz=20.0)
    data = np.load(tmp_path / 'r.npz')
    assert data['features'].shape[1] == 6 and np.all(np.isfinite(data['features']))


def test_cmd_absent_marks_recording_and_builds_features(tmp_path):
    streams, _ = make_streams(duration=40.0)
    rec = convert(streams, ConversionConfig(cmd_source='absent'))
    assert not rec.has_commands and np.all(rec.cmd == 0) and len(rec.cmd_t) > 100
    rec.save(tmp_path / 'r.npz', rate_hz=20.0)
    back = Recording.load(tmp_path / 'r.npz')
    assert back.has_commands is False
    assert np.load(tmp_path / 'r.npz')['features'].shape[1] == 6
    assert convert(streams, ConversionConfig(cmd_source='wheel')).has_commands


def test_duplicate_timestamps_are_dropped():
    streams, _ = make_streams(duration=40.0)
    k = 50
    streams.wheel_t = np.insert(streams.wheel_t, k, streams.wheel_t[k])
    streams.wheel = np.insert(streams.wheel, k, streams.wheel[k] + 0.01, axis=0)
    streams.imu_t = np.insert(streams.imu_t, 7, streams.imu_t[7])
    streams.gyro = np.insert(streams.gyro, 7, streams.gyro[7], axis=0)
    streams.accel = np.insert(streams.accel, 7, streams.accel[7], axis=0)
    cfg = ConversionConfig(cmd_source='absent')
    rec = convert(streams, cfg)
    assert np.isfinite(rec.imu).all() and np.isfinite(rec.gt).all()
    assert np.all(np.diff(rec.wheel_t) > 0) and np.all(np.diff(rec.imu_t) > 0)
    assert cfg.info['duplicates_dropped'] == {'imu': 1, 'wheel': 1, 'fix': 0}


def test_wrong_direction_flag_is_corrected():
    """The v1 odometry's direction flag can claim reversing while driving forward."""
    streams, _ = make_streams(duration=120.0)
    true_wheel = streams.wheel.copy()
    bad = (streams.wheel_t > 60.0) & (streams.wheel_t < 110.0)
    streams.wheel[bad] *= -1.0                       # flag says reverse: v and w flip
    cfg = ConversionConfig(cmd_source='absent')
    rec = convert(streams, cfg)
    moving = np.abs(true_wheel[:, 0]) > 0.05
    assert np.mean(np.sign(rec.wheel[moving, 0]) == np.sign(true_wheel[moving, 0])) > 0.97
    assert 0.3 < cfg.info['direction_flipped_fraction'] < 0.5
    kept = convert(streams, ConversionConfig(cmd_source='absent', fix_direction=False))
    assert np.array_equal(kept.wheel, streams.wheel[np.argsort(streams.wheel_t, kind='stable')])


def test_reference_heading_ignores_wheel_direction():
    """Ground-truth yaw must not depend on the (unreliable) odometry direction."""
    streams, truth = make_streams(duration=120.0)
    good = convert(streams, ConversionConfig(cmd_source='absent', fix_direction=False))
    streams.wheel[(streams.wheel_t > 30) & (streams.wheel_t < 90)] *= -1.0
    bad = convert(streams, ConversionConfig(cmd_source='absent', fix_direction=False))
    d = np.angle(np.exp(1j * (good.gt[:, 2] - bad.gt[:, 2])))
    assert np.max(np.abs(d)) < 1e-3          # (IMU gravity step uses |wheel v| slightly)


def test_turn_rate_faults_are_labelled():
    streams, _ = make_streams(duration=120.0)
    hit = (streams.wheel_t > 40) & (streams.wheel_t < 46)
    streams.wheel[hit, 1] = -streams.wheel[hit, 1] - 0.3       # wrong sign and size
    cfg = ConversionConfig(cmd_source='absent', slip_labels=False)
    rec = convert(streams, cfg)
    types = rec.event_types()
    yaw = [(a, b) for n, a, b in rec.label_intervals() if types[n] == 'wheel_yaw_natural']
    assert any(a < 44 and b > 42 for a, b in yaw)
    assert sum(b - a for a, b in yaw) < 15


def test_circular_mean_has_no_wrap_steps():
    from mamba_ekf.datasets.rosario import running_circular_mean
    rng = np.random.default_rng(0)
    t = np.arange(0, 100, 0.2)
    ang = np.angle(np.exp(1j * (np.pi + rng.normal(0, 0.4, len(t)))))   # around +-pi
    m = running_circular_mean(t, ang, 10.0)
    assert np.all(np.abs(np.angle(np.exp(1j * (m - np.pi)))) < 0.2)


# ------------------------------------------------------------------ bag reader
def test_read_bag_without_rosbags_explains(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith('rosbags'):
            raise ImportError('no rosbags')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(ImportError, match='pure-Python "rosbags"'):
        rosario.read_bag('sequence01.bag')


def test_read_bag_rejects_split_parts(monkeypatch):
    pytest.importorskip('rosbags')
    with pytest.raises(SystemExit, match='cat sequence01.bag'):
        rosario.read_bag('sequence01.bag.00')


# ---------------------------------------------------------------------- stats
def test_stats_recover_calibration(converted):
    rec, _, _ = converted
    s = stats.recording_stats(rec)
    assert abs(s['yaw_rate']['vs_gyro']['gain'] - 1.1) < 0.05
    assert abs(s['yaw_rate']['gyro_bias'] - 0.004) < 0.003
    assert s['raw_imu']['standstill']['gyro_wz_std'] == pytest.approx(0.01, rel=0.3)
    assert s['longitudinal']['slip_ratio']['p50'] == pytest.approx(0.0, abs=0.05)
    assert s['driving']['reversing_fraction'] > 0.01
    assert 70 < s['driving']['distance_m'] < 110
    assert s['gps']['horizontal_rms'] == pytest.approx(np.sqrt(2 * (1.5 ** 2 + 1.0 ** 2)), rel=0.5)
    assert s['labels']['types'] == ['wheel_slip_natural']
    assert s['command'] is None
    json.dumps(s)


def test_stats_command_lag_and_noise_on_sim_like_recording():
    rng = np.random.default_rng(0)
    dt = 0.01
    t = np.arange(0, 120, dt)
    cmd_v = np.repeat(rng.uniform(0, 1.2, len(t) // 500 + 1), 500)[:len(t)]
    cmd_w = np.repeat(rng.uniform(-0.5, 0.5, len(t) // 500 + 1), 500)[:len(t)]
    lag = 30                                               # 0.3 s
    v = np.concatenate([np.zeros(lag), cmd_v[:-lag]])
    w = np.concatenate([np.zeros(lag), cmd_w[:-lag]])
    yaw = np.cumsum(w) * dt
    x, y = np.cumsum(v * np.cos(yaw)) * dt, np.cumsum(v * np.sin(yaw)) * dt
    wi = slice(None, None, 5)
    rec = Recording(
        imu_t=t, imu=np.column_stack([w + rng.normal(0, 0.02, len(t)), rng.normal(0, 0.5, len(t))]),
        wheel_t=t[wi], wheel=np.column_stack([1.05 * v[wi], 0.8 * w[wi]]),
        cmd_t=t[wi], cmd=np.column_stack([cmd_v[wi], cmd_w[wi]]),
        gt_t=t, gt=np.column_stack([x, y, yaw]), name='sim')
    s = stats.recording_stats(rec)
    assert s['command']['v']['lag_s'] == pytest.approx(0.3, abs=0.05)
    assert s['command']['w']['lag_s'] == pytest.approx(0.3, abs=0.05)
    assert s['yaw_rate']['vs_gyro']['gain'] == pytest.approx(0.8, abs=0.03)
    assert s['longitudinal']['fit_wheel_on_true']['scale'] == pytest.approx(1.05, abs=0.03)
    band_rms = [b['rms'] for b in s['raw_imu']['vibration']['spectrum']['imu_ax']['bands']]
    assert band_rms[-1] > band_rms[0]                      # white noise: wide band dominates
    assert s['gps'] is None


def test_stats_cli_pools(tmp_path, converted):
    rec, _, _ = converted
    paths = []
    for name in ('a', 'b'):
        rec.name = name
        rec.save(tmp_path / f'{name}.npz')
        paths.append(str(tmp_path / f'{name}.npz'))
    rec.name = 'synthetic_rosario'
    out = tmp_path / 'stats.json'
    stats.main(paths + ['-o', str(out)])
    data = json.loads(out.read_text())
    assert set(data['recordings']) == {'a', 'b'}
    assert data['pooled']['yaw_rate']['vs_gyro']['gain'] == pytest.approx(1.1, abs=0.05)
