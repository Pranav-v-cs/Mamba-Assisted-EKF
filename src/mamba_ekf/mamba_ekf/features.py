"""Feature layout shared by the runtime node and the offline training tools.

Both sides sample the latest value of each signal (zero-order hold) on a fixed
time grid, so the model sees identical inputs online and offline.
"""

from dataclasses import dataclass

import numpy as np


FEATURES = ('cmd_v', 'cmd_w', 'imu_ax', 'imu_wz', 'wheel_v', 'wheel_w')

# Extra channels of the GPS tasks: distance [m] between the latest fix and the one
# ``baseline`` seconds before it. Heading-free, so it needs no filter state, and only
# ever a target, never a model input; NaN without recent fixes. See mamba_ekf.gps_check.
GPS_BASELINES = {'gps_step': 2.0, 'gps_track': 4.0}
GPS_FEATURES = tuple(GPS_BASELINES)
FEATURES_GPS = FEATURES + GPS_FEATURES
GPS_MAX_AGE = 2.0             # s; an older latest fix says nothing about now

# Legacy layout (task 'autoregressive'): every channel predicted one step ahead from
# the history of all channels. Checkpoints without a 'task' entry use it.
TARGETS = ('imu_ax', 'imu_wz', 'wheel_v', 'wheel_w')
TARGET_IDX = [FEATURES.index(t) for t in TARGETS]

# Which predicted channels feed which noise scale in the ESEKF (legacy layout).
GROUPS = {
    'q_scale': [TARGETS.index('imu_ax'), TARGETS.index('imu_wz')],
    'r_wheel_scale': [TARGETS.index('wheel_v'), TARGETS.index('wheel_w')],
}

# Noise scale fed by each sensor's channels.
SENSOR_GROUP = {'imu': 'q_scale', 'wheel': 'r_wheel_scale'}


@dataclass(frozen=True)
class Head:
    """One sub-network: predicts ``targets`` from the history of ``inputs`` only."""
    targets: tuple[str, ...]
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class Task:
    """What the dynamics model predicts.

    ``horizon`` 1: the output at row t predicts the targets at row t + 1 from rows <= t.
    ``horizon`` 0: the output at row t predicts the targets at row t from rows <= t;
    only meaningful when a head never sees its own targets.
    """
    name: str
    heads: tuple[Head, ...]
    horizon: int

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(t for h in self.heads for t in h.targets)

    @property
    def target_idx(self) -> list[int]:
        return [self.features.index(t) for t in self.targets]

    @property
    def uses_gps(self) -> bool:
        return any(t in GPS_FEATURES for t in self.targets)

    @property
    def features(self) -> tuple[str, ...]:
        """Column layout of the feature rows this task needs."""
        return FEATURES_GPS if self.uses_gps else FEATURES

    @property
    def groups(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, t in enumerate(self.targets):
            if t in GPS_FEATURES:         # judged per fix by gps_check.GpsCheck
                continue
            out.setdefault(SENSOR_GROUP[t.split('_')[0]], []).append(i)
        return out

    def head_masks(self) -> list[list[float]]:
        return [[float(f in h.inputs) for f in self.features] for h in self.heads]


_CMD = ('cmd_v', 'cmd_w')
TASKS = {
    # Every channel one step ahead from all channels. At 20 Hz the wheel and gyro
    # channels are nearly constant between samples, so copying the last value already
    # predicts them; kept as the baseline/ablation for the consistency task.
    'autoregressive': Task('autoregressive', (Head(TARGETS, FEATURES),), horizon=1),
    # Cross-sensor consistency: what each sensor should read now, given the commands and
    # the *other* sensor. Wheel speed/turn rate from commands + IMU; gyro turn rate from
    # commands + wheels. No head sees its own sensor, so persistence is unavailable and a
    # sustained slip or sensor fault leaves a sustained residual. imu_ax is input only:
    # at 20 Hz it is dominated by vibration that no model can predict.
    'consistency': Task('consistency', (
        Head(('wheel_v', 'wheel_w'), _CMD + ('imu_ax', 'imu_wz')),
        Head(('imu_wz',), _CMD + ('wheel_v', 'wheel_w')),
    ), horizon=0),
    # The same heads without the command inputs, for robots that do not log their
    # commands (e.g. the teleoperated Rosario dataset): wheels from the IMU only, gyro
    # from the wheels only. Sustained slip at constant speed is largely invisible to it
    # (no acceleration either way); onsets, stops and turn-rate disagreement are not.
    'consistency_nocmd': Task('consistency_nocmd', (
        Head(('wheel_v', 'wheel_w'), ('imu_ax', 'imu_wz')),
        Head(('imu_wz',), ('wheel_v', 'wheel_w')),
    ), horizon=0),
}
# The same models with a third head that cross-checks GPS: how far GPS should say the
# robot moved, from everything except GPS.
for _name in ('consistency', 'consistency_nocmd'):
    _heads = TASKS[_name].heads
    _inputs = tuple(f for f in FEATURES if any(f in h.inputs for h in _heads))
    _gps_name = _name.replace('consistency', 'consistency_gps')
    TASKS[_gps_name] = Task(_gps_name, _heads + (Head(GPS_FEATURES, _inputs),), horizon=0)

COMMAND_FEATURES = ('cmd_v', 'cmd_w')


def task_from_checkpoint(ckpt: dict) -> Task:
    """The task a checkpoint was trained on (legacy checkpoints: autoregressive)."""
    name = ckpt.get('task', 'autoregressive')
    if name not in TASKS:
        raise ValueError(f'checkpoint trained on unknown task {name!r}')
    return TASKS[name]


def gps_distances(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """GPS_FEATURES at each fix: distance to the fix ``baseline`` seconds earlier, scaled
    to exactly that baseline; NaN if there is no such fix (start, outage)."""
    out = np.full((len(t), len(GPS_FEATURES)), np.nan)
    for j, base in enumerate(GPS_BASELINES.values()):
        ref = np.searchsorted(t, t - base + 0.05, side='right') - 1    # 50 ms jitter
        ok = ref >= 0
        dt = t[ok] - t[ref[ok]]
        dist = np.linalg.norm(xy[ok] - xy[ref[ok]], axis=1)
        out[ok, j] = np.where(dt <= 1.5 * base, dist * base / np.maximum(dt, 1e-9), np.nan)
    return out


def zoh_resample(series: dict[str, tuple[np.ndarray, np.ndarray]],
                 rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample per-feature (times, values) onto a common grid.

    ``series`` maps every name in FEATURES to sorted timestamps [s] and values.
    The grid starts once every feature has at least one sample.
    """
    missing = [f for f in FEATURES if f not in series or len(series[f][0]) == 0]
    if missing:
        raise ValueError(f'no samples for features: {missing}')
    t0 = max(series[f][0][0] for f in FEATURES)
    t1 = min(series[f][0][-1] for f in FEATURES)
    grid = np.arange(t0, t1, 1.0 / rate_hz)
    out = np.empty((len(grid), len(FEATURES)), dtype=np.float32)
    for j, name in enumerate(FEATURES):
        t, v = series[name]
        idx = np.searchsorted(t, grid, side='right') - 1
        out[:, j] = v[idx]
    return grid, out
