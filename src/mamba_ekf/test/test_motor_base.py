"""Realistic base (mamba_ekf_sim.base): SDF rewrite, set-point ramp, encoder odometry."""
import math
import sys
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[2] / 'mamba_ekf_sim'
sys.path.insert(0, str(SIM))
from mamba_ekf_sim.base import (EncoderOdometry, MotorParams, SetpointLimiter,  # noqa: E402
                                motor_model_sdf, sample_motor, wheel_speeds)
sys.path.remove(str(SIM))

MODEL_SDF = SIM / 'models' / 'diff_bot' / 'model.sdf'


def test_motor_sdf_replaces_diff_drive_with_torque_limited_controllers():
    params = MotorParams(torque_max=1.1, p_gain=0.25, i_gain=0.9)
    sdf = motor_model_sdf(MODEL_SDF.read_text(), params)
    assert 'DiffDrive' not in sdf
    assert sdf.count('gz::sim::systems::JointController') == 2
    assert '<use_force_commands>true</use_force_commands>' in sdf
    assert '<cmd_max>1.1</cmd_max>' in sdf and '<cmd_min>-1.1</cmd_min>' in sdf
    assert '/model/diff_bot/joint/left_wheel_joint/cmd_vel' in sdf
    assert 'JointStatePublisher' in sdf and sdf.rstrip().endswith('</sdf>')
    assert f'<mass>{params.base_mass + params.payload:g}</mass>' in sdf
    assert sdf.count('<dynamics><damping>') == 2
    assert '<ixx>0.3125</ixx>' in sdf                       # 0.1 * 25 kg / 8 kg
    with pytest.raises(ValueError):
        motor_model_sdf(sdf, params)


def test_sample_motor_is_seeded_and_bounded():
    a, b, c = sample_motor(3), sample_motor(3), sample_motor(4)
    assert a == b and a != c
    nominal = MotorParams()
    for p in (sample_motor(s) for s in range(50)):
        assert 0.8 * nominal.torque_max <= p.torque_max <= 1.2 * nominal.torque_max
        assert abs(p.radius_error) <= 0.005 and abs(p.separation_error) <= 0.01
        assert 0.0 <= p.payload <= 20.0


def test_wheel_speeds():
    left, right = wheel_speeds(1.0, 0.0, 0.1, 0.4)
    assert left == right == pytest.approx(10.0)
    left, right = wheel_speeds(0.0, 1.0, 0.1, 0.4)
    assert left == pytest.approx(-2.0) and right == pytest.approx(2.0)


def test_setpoint_limiter_ramps_and_times_out():
    lim = SetpointLimiter(MotorParams(accel_max=1.0, cmd_timeout=0.5))
    lim.command(0.0, 2.0, 0.0)
    v = [lim.update(0.01 * k, 0.01)[0] for k in range(1, 51)]
    assert v[-1] == pytest.approx(0.5, abs=1e-9)             # 1 m/s^2 for 0.5 s
    assert all(b >= a for a, b in zip(v, v[1:]))
    v_after = [lim.update(0.5 + 0.01 * k, 0.01)[0] for k in range(1, 60)]
    assert v_after[-1] < v[-1]                               # no command for > 0.5 s
    lim2 = SetpointLimiter(MotorParams())
    assert lim2.update(1.0, 0.01) == (0.0, 0.0)              # never commanded


def test_encoder_odometry_quantises_and_integrates():
    p = MotorParams(encoder_cpr=1024, odom_rate=50.0)
    odo = EncoderOdometry(p)
    r = p.wheel_radius
    omega = 0.5 / r                                          # 0.5 m/s straight
    samples = [odo.update(k * 0.001, omega * k * 0.001, omega * k * 0.001)
               for k in range(0, 2001)]
    assert sum(samples) == 100                               # 2 s at 50 Hz
    assert odo.v == pytest.approx(0.5, abs=2 * 2 * math.pi * r / 1024 * 50)
    assert odo.w == pytest.approx(0.0, abs=1e-9)
    assert odo.x == pytest.approx(1.0, abs=0.01) and abs(odo.y) < 1e-9
    resolution = 2 * math.pi / 1024 * r * 50                 # m/s per count at 50 Hz
    assert abs(odo.v / resolution - round(odo.v / resolution)) < 1e-6


def test_encoder_odometry_uses_believed_geometry():
    p = MotorParams(radius_error=0.01, encoder_cpr=4096)
    odo = EncoderOdometry(p)
    omega = 1.0 / p.wheel_radius
    for k in range(0, 1001):
        odo.update(k * 0.001, omega * k * 0.001, omega * k * 0.001)
    assert odo.x == pytest.approx(1.01, rel=2e-3)            # reads 1 % long
