"""Makes a simulated GPS stream look like the receiver of the Rosario v1 dataset."""

import re

import numpy as np

from mamba_ekf.geo import EARTH_RADIUS

# Rosario v1's GPS (sequences 02 and 04, fault-free): one fix per second whose error
# against wheel + gyro dead reckoning is white with ~1.5 m std per axis, reported as
# 1.8 m. The simulated receiver gives 10 fixes per second with ~0.93 m.
ROSARIO_GPS_PERIOD = 1.0
ROSARIO_GPS_EXTRA_STD = 1.18          # sqrt(1.5^2 - 0.93^2)
ROSARIO_GPS_REPORTED_STD = 1.8


def rosario_gps(arrays: dict, name: str) -> dict:
    """The simulated GPS stream thinned to 1 Hz, with Rosario v1's noise level."""
    t = np.asarray(arrays['gps_t'], float)
    second = np.floor((t - t[0]) / ROSARIO_GPS_PERIOD + 1e-3)
    keep = np.unique(second, return_index=True)[1]
    gps = np.asarray(arrays['gps'], float)[keep]
    digits = re.findall(r'\d+', name)
    rng = np.random.default_rng([int(digits[-1]) if digits else 0, 0x677073])
    north, east = rng.normal(0.0, ROSARIO_GPS_EXTRA_STD, (2, len(gps)))
    gps[:, 0] += np.degrees(north / EARTH_RADIUS)
    gps[:, 1] += np.degrees(east / (EARTH_RADIUS * np.cos(np.radians(gps[:, 0]))))
    out = {'gps_t': t[keep], 'gps': gps,
           'gps_cov': np.tile(np.eye(2) * ROSARIO_GPS_REPORTED_STD ** 2, (len(gps), 1, 1))}
    if len(arrays.get('gps_status', [])) == len(t):
        out['gps_status'] = np.asarray(arrays['gps_status'])[keep]
    return out
