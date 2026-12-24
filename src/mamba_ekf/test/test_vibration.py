import numpy as np

from mamba_ekf.vibration import VibrationModel, add_vibration, band_noise


def test_band_noise_has_unit_rms_and_stays_in_band():
    rng = np.random.default_rng(0)
    x = band_noise(14000, 140.0, 5.0, 10.0, rng)
    assert abs(np.sqrt(np.mean(x ** 2)) - 1.0) < 1e-9
    f = np.fft.rfftfreq(len(x), 1 / 140.0)
    p = np.abs(np.fft.rfft(x)) ** 2
    assert p[(f < 5.0) | (f >= 10.0)].sum() < 1e-9 * p.sum()


def test_vibration_scales_with_speed_and_hits_target():
    rng = np.random.default_rng(1)
    t = np.arange(0, 200, 1 / 140)
    speed = np.where(t < 100, 0.0, 1.14)
    zeros = np.zeros((len(t), 3))
    m = VibrationModel(run_scale=(1.0, 1.0))
    gyro, accel, info = add_vibration(t, zeros, zeros, t, speed, rng, m)
    assert info['run_scale'] == 1.0
    still, moving = (t > 5) & (t < 95), t > 105
    assert np.std(accel[still, 0]) < 1e-9
    target = np.sqrt(sum(r ** 2 for *_, r in m.bands['accel_x']))
    assert abs(np.std(accel[moving, 0]) / target - 1) < 0.05
    target_w = np.sqrt(sum(r ** 2 for *_, r in m.bands['gyro_z']))
    assert abs(np.std(gyro[moving, 2]) / target_w - 1) < 0.05
    assert np.all(gyro[:, :2] == 0) and np.all(accel[:, 1:] == 0)
