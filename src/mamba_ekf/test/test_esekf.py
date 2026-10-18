import numpy as np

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
