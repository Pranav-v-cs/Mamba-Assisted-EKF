"""Prediction tasks: consistency layout, multi-head models, horizon-0 monitoring."""
import numpy as np
import pytest
import torch

from mamba_ekf.features import FEATURES, TASKS, task_from_checkpoint
from mamba_ekf.models import build_model, load_checkpoint, save_checkpoint
from mamba_ekf.models.grouped import GroupedDynamics
from mamba_ekf.monitor import MambaMonitor, MonitorParams
from mamba_ekf.training.train import WindowDataset, lagged_linear_mse, linear_baseline

CONSISTENCY = TASKS['consistency']


def heads_of(task):
    return [{'n_out': len(h.targets), 'input_mask': m}
            for h, m in zip(task.heads, task.head_masks())]


def consistency_checkpoint(tmp_path, arch='mamba', window=10, task='consistency'):
    torch.manual_seed(0)
    task_ = TASKS[task]
    model = build_model(arch, len(FEATURES), len(task_.targets), backend='ref',
                        heads=heads_of(task_), d_model=16, n_layers=1)
    rng = np.random.default_rng(0)
    path = tmp_path / f'{arch}_{task}.pt'
    save_checkpoint(path, model, rng.normal(size=6), rng.uniform(0.5, 2.0, 6),
                    np.full(len(task_.targets), 0.05),
                    extra={'rate_hz': 20.0, 'window': window, 'task': task,
                           'targets': list(task_.targets), 'horizon': 0})
    return str(path)


def test_consistency_heads_never_see_their_own_sensor():
    for head in CONSISTENCY.heads:
        sensors = {t.split('_')[0] for t in head.targets}
        assert not any(f.split('_')[0] in sensors for f in head.inputs)
    assert 'imu_ax' not in CONSISTENCY.targets
    assert CONSISTENCY.horizon == 0
    groups = CONSISTENCY.groups
    assert [CONSISTENCY.targets[i] for i in groups['r_wheel_scale']] == ['wheel_v', 'wheel_w']
    assert [CONSISTENCY.targets[i] for i in groups['q_scale']] == ['imu_wz']
    assert task_from_checkpoint({}) is TASKS['autoregressive']
    with pytest.raises(ValueError):
        task_from_checkpoint({'task': 'telepathy'})


@pytest.mark.parametrize('arch', ['mamba', 'gru', 'linear'])
def test_grouped_heads_are_isolated_and_stream_matches_forward(arch):
    torch.manual_seed(0)
    model = build_model(arch, len(FEATURES), 3, backend='ref', heads=heads_of(CONSISTENCY),
                        d_model=16, n_layers=1).eval()
    assert isinstance(model, GroupedDynamics) and model.arch == arch
    x = torch.randn(2, 30, len(FEATURES))
    y = model(x)
    assert y.shape == (2, 30, 3)
    wheel_in = [FEATURES.index('wheel_v'), FEATURES.index('wheel_w')]
    imu_in = [FEATURES.index('imu_ax'), FEATURES.index('imu_wz')]
    x2 = x.clone()
    x2[..., wheel_in] += 5.0
    assert torch.allclose(model(x2)[..., :2], y[..., :2])        # wheel head ignores wheels
    x3 = x.clone()
    x3[..., imu_in] += 5.0
    assert torch.allclose(model(x3)[..., 2:], y[..., 2:])        # gyro head ignores IMU
    state = model.init_state(batch_size=2)
    with torch.no_grad():
        stepped = torch.stack([model.step(x[:, t], state) for t in range(30)], dim=1)
    assert torch.allclose(stepped, y, atol=1e-4)


def test_grouped_checkpoint_round_trip(tmp_path):
    path = consistency_checkpoint(tmp_path)
    model, ckpt = load_checkpoint(path)
    assert isinstance(model, GroupedDynamics)
    assert ckpt['task'] == 'consistency'
    assert model(torch.zeros(1, 5, len(FEATURES))).shape == (1, 5, 3)


@pytest.mark.parametrize('mode', ['window', 'stream'])
def test_horizon0_monitor_push_matches_predict_sequence(tmp_path, mode):
    window = 10
    monitor = MambaMonitor(consistency_checkpoint(tmp_path, window=window),
                           MonitorParams(mode=mode), device='cpu')
    assert monitor.horizon == 0 and monitor.targets == CONSISTENCY.targets
    feats = np.random.default_rng(1).normal(size=(40, len(FEATURES))).astype(np.float32)
    batch = monitor.predict_sequence(feats)
    assert np.isnan(batch[:window - 1]).all() and np.isfinite(batch[window - 1:]).all()
    live = [monitor.push(f) for f in feats]
    assert all(o is None for o in live[:window - 1])
    pushed = np.array([o.predicted for o in live[window - 1:]])
    assert np.allclose(pushed, batch[window - 1:], atol=1e-4)


def test_horizon0_prediction_uses_the_current_sample(tmp_path):
    monitor = MambaMonitor(consistency_checkpoint(tmp_path, window=10),
                           MonitorParams(mode='window'), device='cpu')
    feats = np.random.default_rng(2).normal(size=(20, len(FEATURES))).astype(np.float32)
    changed = feats.copy()
    changed[-1, FEATURES.index('imu_wz')] += 3.0     # the wheel head's input at row i
    a, b = monitor.predict_sequence(feats), monitor.predict_sequence(changed)
    assert np.allclose(a[:-1], b[:-1], equal_nan=True)
    assert not np.allclose(a[-1, :2], b[-1, :2])
    assert np.allclose(a[-1, 2], b[-1, 2])           # gyro head never sees imu_wz


def test_window_dataset_horizons():
    seq = np.arange(30 * len(FEATURES), dtype=np.float32).reshape(30, len(FEATURES))
    idx = CONSISTENCY.target_idx
    same = WindowDataset([seq], window=5, stride=5, target_idx=idx, horizon=0)
    nxt = WindowDataset([seq], window=5, stride=5, target_idx=idx, horizon=1)
    x0, y0 = same[0]
    x1, y1 = nxt[0]
    assert torch.equal(x0, x1)
    assert torch.equal(y0, torch.from_numpy(seq[0:5][:, idx]))
    assert torch.equal(y1, torch.from_numpy(seq[1:6][:, idx]))


def test_linear_baseline_recovers_a_linear_relation():
    rng = np.random.default_rng(0)

    def seq(n):
        s = rng.normal(size=(n, len(FEATURES))).astype(np.float32)
        s[:, FEATURES.index('wheel_w')] = s[:, 1]                     # = cmd_w
        s[:, FEATURES.index('imu_wz')] = 0.5 * s[:, 5] + s[:, 1]      # from wheel_w, cmd_w
        s[:, FEATURES.index('wheel_v')] = 2 * s[:, 0] - s[:, 3]       # from cmd_v, imu_wz
        return s

    tr, va = [seq(500)], [seq(200)]
    masks = lambda ss: [np.zeros(len(s), dtype=bool) for s in ss]
    mse = linear_baseline(CONSISTENCY, tr, masks(tr), va, masks(va), np.ones(len(FEATURES)))
    assert mse.shape == (3,) and np.all(mse < 1e-8)


def test_lagged_linear_uses_history():
    """A target that is a delayed input is invisible to one lag and exact with enough."""
    rng = np.random.default_rng(1)

    def seq(n):
        s = rng.normal(size=(n, len(FEATURES))).astype(np.float32)
        delayed = np.roll(s[:, 0], 4)
        s[:, FEATURES.index('wheel_v')] = delayed                     # cmd_v, 4 rows ago
        s[:, FEATURES.index('wheel_w')] = s[:, 1]
        s[:, FEATURES.index('imu_wz')] = s[:, 1]
        return s

    tr, va = [seq(600)], [seq(300)]
    masks = [np.zeros(600, dtype=bool)], [np.zeros(300, dtype=bool)]
    args = (CONSISTENCY, tr, masks[0], va, masks[1], np.ones(len(FEATURES)))
    one = lagged_linear_mse(*args, lags=1, window=20)
    five = lagged_linear_mse(*args, lags=5, window=20)
    assert one[0] > 0.5 and np.all(five < 1e-6)
    va[0][150] = 1e3                                   # disturbed row: excluded
    masks[1][0][150] = True
    assert np.all(lagged_linear_mse(*args, lags=5, window=20) < 1e-6)


def test_nocmd_task_and_command_guard(tmp_path):
    from types import SimpleNamespace
    nocmd = TASKS['consistency_nocmd']
    assert nocmd.targets == CONSISTENCY.targets and nocmd.groups == CONSISTENCY.groups
    assert not any(f.startswith('cmd') for h in nocmd.heads for f in h.inputs)
    with_cmd = MambaMonitor(consistency_checkpoint(tmp_path), device='cpu')
    without = MambaMonitor(consistency_checkpoint(tmp_path, task='consistency_nocmd'),
                           device='cpu')
    assert with_cmd.uses_commands and not without.uses_commands
    no_cmds = SimpleNamespace(name='teleop', has_commands=False)
    with pytest.raises(ValueError, match='no logged commands'):
        with_cmd.check_recording(no_cmds)
    without.check_recording(no_cmds)
    with_cmd.check_recording(SimpleNamespace(name='auto', has_commands=True))
    # the command values cannot reach a no-command model
    x = np.random.default_rng(0).normal(size=(30, len(FEATURES)))
    y = x.copy()
    y[:, :2] = 1e3
    assert np.allclose(without.predict_sequence(x), without.predict_sequence(y),
                       equal_nan=True)


def test_cached_monitor_matches_full_monitor(tmp_path):
    """Evaluation workers replay cached predictions with a torch-free CachedMonitor:
    it must behave exactly like the MambaMonitor it describes."""
    from types import SimpleNamespace
    from mamba_ekf.monitor_meta import CachedMonitor, MonitorMeta, meta_path
    ckpt = consistency_checkpoint(tmp_path)
    params = MonitorParams(threshold=1.5, gain=2.0, ewma_alpha=0.2)
    full = MambaMonitor(ckpt, params, device='cpu')
    full.meta().save(meta_path(ckpt))
    light = CachedMonitor(MonitorMeta.load(meta_path(ckpt)), params)
    assert light.params == full.params and light.rate_hz == full.rate_hz
    assert light.targets == list(full.targets) and light.groups == full.groups
    assert np.array_equal(light.target_idx_np, full.target_idx_np)
    rng = np.random.default_rng(1)
    a, b = full.make_detector(), light.make_detector()
    for _ in range(50):
        pred, obs = rng.normal(size=len(full.targets)), rng.normal(size=len(full.targets))
        assert a.update(pred, obs) == b.update(pred, obs)
    no_cmds = SimpleNamespace(name='teleop', has_commands=False)
    with pytest.raises(ValueError, match='no logged commands'):
        light.check_recording(no_cmds)
    with pytest.raises(RuntimeError):
        light.predict_sequence(np.zeros((5, len(FEATURES))))
