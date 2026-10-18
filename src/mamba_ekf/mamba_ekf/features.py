"""Feature layout shared by the runtime node and the offline training tools.

Both sides sample the latest value of each signal (zero-order hold) on a fixed
time grid, so the model sees identical inputs online and offline.
"""

import numpy as np

FEATURES = ('cmd_v', 'cmd_w', 'imu_ax', 'imu_wz', 'wheel_v', 'wheel_w')
TARGETS = ('imu_ax', 'imu_wz', 'wheel_v', 'wheel_w')
TARGET_IDX = [FEATURES.index(t) for t in TARGETS]

# Which predicted channels feed which noise scale in the ESEKF.
GROUPS = {
    'q_scale': [TARGETS.index('imu_ax'), TARGETS.index('imu_wz')],
    'r_wheel_scale': [TARGETS.index('wheel_v'), TARGETS.index('wheel_w')],
}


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
