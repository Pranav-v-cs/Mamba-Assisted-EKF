"""Synthetic recordings for exercising the offline pipeline in tests.

A noisy unicycle driving a lazy figure-eight; this is only test scaffolding
for the evaluation code, not a substitute for the Gazebo simulation.
"""

import numpy as np
import pytest

from mamba_ekf.disturbances import DisturbanceInjector
from mamba_ekf.geo import EARTH_RADIUS
from mamba_ekf.recording import LABEL_SEP, Recording

LAT0, LON0 = 11.0, 77.0


def make_recording(duration=60.0, scenario=None, seed=0, name='synthetic') -> Recording:
    rng = np.random.default_rng(seed)
    injector = DisturbanceInjector.from_dict(scenario or {})
    dt = 0.01
    x = y = yaw = 0.0
    cols = {k: [] for k in ('imu_t', 'imu', 'wheel_t', 'wheel', 'gps_t', 'gps', 'cmd_t',
                            'cmd', 'gt_t', 'gt', 'label_t', 'labels', 'label_types')}
    v_prev = 0.0
    for k in range(int(duration / dt)):
        t = k * dt
        v = 0.8 + 0.3 * np.sin(0.2 * t)
        w = 0.4 * np.sin(0.1 * t)
        x += v * np.cos(yaw) * dt
        y += v * np.sin(yaw) * dt
        yaw = (yaw + w * dt + np.pi) % (2 * np.pi) - np.pi
        accel = (v - v_prev) / dt
        v_prev = v

        cols['imu_t'].append(t)
        cols['imu'].append(injector.imu(t, w + 0.01 + rng.normal(0, 0.01),
                                        accel + rng.normal(0, 0.05)))
        cols['gt_t'].append(t)
        cols['gt'].append([x, y, yaw])
        if k % 5 == 0:
            wheel = injector.wheel(t, v + rng.normal(0, 0.02), w + rng.normal(0, 0.02))
            if wheel is not None:
                cols['wheel_t'].append(t)
                cols['wheel'].append(wheel)
            cols['cmd_t'].append(t)
            cols['cmd'].append([v, w])
        if k % 10 == 0:
            cols['label_t'].append(t)
            cols['labels'].append(LABEL_SEP.join(injector.active_names(t)))
            cols['label_types'].append(LABEL_SEP.join(injector.active_types(t)))
        if k % 100 == 0:
            lat = LAT0 + np.degrees((y + rng.normal(0, 0.5)) / EARTH_RADIUS)
            lon = LON0 + np.degrees((x + rng.normal(0, 0.5))
                                    / (EARTH_RADIUS * np.cos(np.radians(LAT0))))
            fix = injector.gps(t, lat, lon)
            if fix is not None:
                cols['gps_t'].append(t)
                cols['gps'].append(fix)

    arrays = {k: np.asarray(v) for k, v in cols.items()}
    n_gps = len(arrays['gps_t'])
    arrays['gps_cov'] = np.tile(np.eye(2) * 0.25, (n_gps, 1, 1))
    arrays['gps_status'] = np.zeros(n_gps, dtype=int)
    return Recording(**arrays, name=name)


SLIP_SCENARIO = {'seed': 1, 'events': [
    {'type': 'wheel_slip', 'start': 20.0, 'duration': 8.0, 'v_factor': 2.0},
]}


@pytest.fixture(scope='session')
def nominal_recording():
    return make_recording()


@pytest.fixture(scope='session')
def slip_recording():
    return make_recording(scenario=SLIP_SCENARIO, name='slip')
