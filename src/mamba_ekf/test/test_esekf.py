import numpy as np
import pytest

from mamba_ekf.esekf import BG, PX, PY, V, YAW, PlanarESEKF, wrap_angle


def simulate(ekf, steps=2000, dt=0.01, v=1.0, w=0.1, gyro_bias=0.02, rng=None,
             wheel_slip=None):
    """Drive a unicycle on an arc; returns the true final state."""
    rng = rng or np.random.default_rng(0)
    px = py = yaw = 0.0
    for k in range(steps):
        px += v * np.cos(yaw) * dt
        py += v * np.sin(yaw) * dt
        yaw = wrap_angle(yaw + w * dt)
        ekf.predict(w + gyro_bias + rng.normal(0, 0.01), rng.normal(0, 0.05), dt)
        if k % 5 == 0:
            v_wheel = v * (wheel_slip if wheel_slip else 1.0)
            ekf.update_wheel(v_wheel + rng.normal(0, 0.02), w + rng.normal(0, 0.02))
        if k % 100 == 0:
            ekf.update_gps(px + rng.normal(0, 0.5), py + rng.normal(0, 0.5))
    return np.array([px, py, yaw])


def test_tracks_arc_and_estimates_gyro_bias():
    ekf = PlanarESEKF(initial_std=(1.0, 1.0, 0.1, 0.5, 0.05, 0.5))
    truth = simulate(ekf)
    assert np.hypot(*(ekf.x[[PX, PY]] - truth[:2])) < 1.0
    assert abs(wrap_angle(ekf.x[YAW] - truth[2])) < 0.1
    assert abs(ekf.x[V] - 1.0) < 0.1
    assert abs(ekf.x[BG] - 0.02) < 0.01


def test_covariance_stays_symmetric_positive_definite():
    ekf = PlanarESEKF()
    simulate(ekf, steps=500)
    assert np.allclose(ekf.P, ekf.P.T)
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0)


def test_gps_gate_rejects_outlier():
    ekf = PlanarESEKF(initial_std=(0.1, 0.1, 0.1, 0.1, 0.01, 0.1))
    result = ekf.update_gps(100.0, 100.0, gate=13.8)
    assert not result.accepted
    assert np.allclose(ekf.x[[PX, PY]], 0.0)


def test_inflated_wheel_noise_limits_slip_damage():
    # 50% wheel slip: trusting the wheels less should keep the speed closer to truth.
    nominal, adapted = PlanarESEKF(), PlanarESEKF()
    adapted.r_wheel_scale = 100.0
    simulate(nominal, wheel_slip=0.5)
    simulate(adapted, wheel_slip=0.5)
    assert abs(adapted.x[V] - 1.0) < abs(nominal.x[V] - 1.0)


def test_gps_gate_lockout_protection():
    from mamba_ekf.localizer import Localizer, LocalizerParams
    from mamba_ekf.geo import EARTH_RADIUS
    loc = Localizer(params=LocalizerParams(gps_gate=13.8, gps_max_rejections=3))
    loc.ekf.P = np.diag([0.01, 0.01, 0.01, 0.01, 1e-4, 1e-2])
    loc.on_imu(0.0, 0.0, 0.0)
    loc.on_gps(11.0, 77.0)                                   # sets the ENU origin
    far = 11.0 + np.degrees(50.0 / EARTH_RADIUS)            # 50 m north
    assert [loc.on_gps(far, 77.0).accepted for _ in range(4)] == [False, False, False, True]
    assert loc.gps_consecutive_rejects == 0


def test_robust_inflation_limits_outlier_pull():
    plain = PlanarESEKF(initial_std=(1.0, 1.0, 0.1, 0.1, 0.01, 0.1))
    robust = PlanarESEKF(initial_std=(1.0, 1.0, 0.1, 0.1, 0.01, 0.1))
    plain.update_gps(20.0, 0.0)
    result = robust.update_gps(20.0, 0.0, inflate_above=5.99)
    assert result.accepted and result.R[0, 0] > result.R_nominal[0, 0]
    assert 0.0 < robust.x[PX] < plain.x[PX]


def test_update_reports_innovation_statistics():
    ekf = PlanarESEKF()
    r = ekf.update_wheel(1.0, 0.0)
    assert r.innovation.shape == (2,) and r.S.shape == (2, 2)
    assert np.isclose(r.nis, r.innovation @ np.linalg.solve(r.S, r.innovation))


def test_wheel_noise_grows_with_speed_and_turn_rate():
    from mamba_ekf.esekf import NoiseParams, PlanarESEKF
    base = NoiseParams(wheel_v_std=0.05, wheel_w_std=0.05)
    scaled = NoiseParams(wheel_v_std=0.05, wheel_w_std=0.05, wheel_v_scale_std=0.02,
                         wheel_w_scale_std=0.1)
    r = {}
    for name, noise in (('base', base), ('scaled', scaled)):
        for w in (0.0, 1.0):
            ekf = PlanarESEKF(noise)
            r[name, w] = np.diag(ekf.update_wheel(2.0, w).R_nominal)
    assert np.allclose(r['base', 0.0], r['base', 1.0])
    assert np.isclose(r['scaled', 1.0][1], 0.05 ** 2 + 0.1 ** 2)
    assert np.isclose(r['scaled', 0.0][1], 0.05 ** 2)
    assert np.isclose(r['scaled', 0.0][0], 0.05 ** 2 + (0.02 * 2.0) ** 2)
    assert np.isclose(PlanarESEKF(NoiseParams(gyro_bias_init_std=0.01)).P[4, 4], 1e-4)


def _locked_out(offset, n=6, relock=True, suspect=False):
    """An overconfident filter driving at 1 m/s receives fixes displaced by offset(i)."""
    from mamba_ekf.geo import EARTH_RADIUS
    from mamba_ekf.localizer import Localizer, LocalizerParams
    loc = Localizer(params=LocalizerParams(gps_gate=13.8, gps_max_rejections=5,
                                           gps_relock=relock))
    loc.gps_suspect = suspect
    loc.on_imu(0.0, 0.0, 0.0)
    loc.on_gps(0.0, 77.0)                                    # ENU origin at the equator
    loc.ekf.x[:] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    loc.ekf.P = np.diag([0.25, 0.25, 0.05 ** 2, 0.01, 1e-6, 1e-4])
    for i in range(1, n + 1):
        for k in range(10):
            loc.on_imu(i - 1 + (k + 1) / 10, 0.0, 0.0)
        east, north = np.array([float(i), 0.0]) + offset(i)
        loc.on_gps(np.degrees(north / EARTH_RADIUS), 77.0 + np.degrees(east / EARTH_RADIUS))
    return loc


def _drift(i):
    return np.array([0.0, 20.0 + 1.0 * i])


def test_relock_widens_heading_when_rejected_fixes_agree():
    before, after = _locked_out(_drift, relock=False), _locked_out(_drift)
    assert (before.gps_relocks, after.gps_relocks) == (0, 1)
    assert before.gps_rejected == after.gps_rejected == 5
    assert after.gps_consecutive_rejects == 0
    # the plain filter stays certain of its heading; the re-locked one no longer is
    assert after.ekf.P[2, 2] > 10 * before.ekf.P[2, 2]
    assert np.all(np.linalg.eigvalsh(after.ekf.P) > 0)


def test_relock_ignores_scattered_fixes_and_suspect_gps():
    rng = np.random.default_rng(0)
    noise = rng.choice([-1.0, 1.0], (7, 2)) * rng.uniform(20, 40, (7, 2))
    for loc in (_locked_out(lambda i: noise[i]), _locked_out(_drift, suspect=True)):
        assert loc.gps_relocks == 0 and loc.gps_rejected == 5
        assert loc.gps_consecutive_rejects == 0              # still accepted ungated


def test_relock_chi2_quantile():
    from mamba_ekf.localizer import chi2_quantile_99
    for dof, exact in ((2, 9.210), (8, 20.090), (16, 32.000)):
        assert chi2_quantile_99(dof) == pytest.approx(exact, rel=0.015)
