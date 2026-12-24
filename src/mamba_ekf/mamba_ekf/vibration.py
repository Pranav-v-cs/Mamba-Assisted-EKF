"""Band-limited, speed-dependent IMU vibration for simulated recordings.

Gazebo's IMU noise is white and its terrain is smooth, so a simulated robot shakes far
less than a real one in a field. This adds the missing shake to the raw forward
acceleration and yaw rate, band by band, scaled with ground speed (vibration comes
from driving over the furrows; the real robot barely shakes at standstill).

ROSARIO_V1 holds the extra RMS per band that brings our simulated Rosario-like robot to
the Rosario v1 dataset (sequences 02 and 04, fault-free stretches, moving): the real
band RMS minus, in quadrature, what the simulator already produced
(results/calibration/{real_calib,sim_smoke}_stats.json, measured with rosario_stats on
a 100 Hz grid, so the top band stops at 50 Hz). In yaw rate the 1-5 Hz band is the
robot rocking in the furrows: real body motion that the steering never causes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# (low Hz, high Hz, extra RMS at ref_speed): accel in m/s^2, gyro in rad/s
ROSARIO_V1: dict[str, list[tuple[float, float, float]]] = {
    'accel_x': [(1.0, 5.0, 1.04), (5.0, 10.0, 1.75), (10.0, 20.0, 0.36), (20.0, 50.0, 1.08)],
    'gyro_z': [(1.0, 5.0, 0.032), (5.0, 10.0, 0.0095), (10.0, 20.0, 0.0067),
               (20.0, 50.0, 0.0074)],
}


@dataclass
class VibrationModel:
    bands: dict[str, list[tuple[float, float, float]]] = field(
        default_factory=lambda: {k: list(v) for k, v in ROSARIO_V1.items()})
    ref_speed: float = 1.14        # m/s, speed the band RMS were measured at (real median)
    max_factor: float = 1.5        # cap on the speed scaling
    speed_tau: float = 1.0         # s, smoothing of the speed that scales the shake
    run_scale: tuple[float, float] = (0.7, 1.3)  # per-run roughness factor range (terrain varies)


def band_noise(n: int, rate: float, lo: float, hi: float,
               rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS Gaussian noise of length n at ``rate`` Hz with power only in [lo, hi)."""
    if n < 4:
        return np.zeros(n)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / rate)
    spec[(f < lo) | (f >= hi)] = 0.0
    x = np.fft.irfft(spec, n)
    rms = np.sqrt(np.mean(x ** 2))
    return x / rms if rms > 0 else x


def add_vibration(imu_t, gyro, accel, speed_t, speed, rng: np.random.Generator,
                  model: VibrationModel | None = None):
    """Copies of (gyro, accel) [N x 3, base frame] with vibration added to gyro z and
    accel x. ``speed`` [m/s] at ``speed_t`` scales it. Returns (gyro, accel, info)."""
    m = model or VibrationModel()
    imu_t = np.asarray(imu_t, float)
    gyro, accel = np.array(gyro, float), np.array(accel, float)
    if len(imu_t) < 4:
        return gyro, accel, {'run_scale': 0.0}
    rate = (len(imu_t) - 1) / (imu_t[-1] - imu_t[0])
    grid = imu_t[0] + np.arange(len(imu_t)) / rate         # uniform, same length
    sp = np.abs(np.interp(grid, speed_t, speed))
    k = max(1, int(round(m.speed_tau * rate)))
    sp = np.convolve(sp, np.ones(k) / k, mode='same')
    factor = np.clip(sp / m.ref_speed, 0.0, m.max_factor)
    scale = float(rng.uniform(*m.run_scale))
    for key, col, arr in (('accel_x', 0, accel), ('gyro_z', 2, gyro)):
        total = np.zeros(len(grid))
        for lo, hi, rms in m.bands[key]:
            total += rms * band_noise(len(grid), rate, lo, min(hi, rate / 2), rng)
        arr[:, col] += np.interp(imu_t, grid, scale * factor * total)
    return gyro, accel, {'run_scale': scale}
