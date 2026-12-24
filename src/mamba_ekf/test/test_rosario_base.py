"""Simulated Rosario robot (mamba_ekf_sim.rosario_base) and the 'rosario' driving profile."""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from mamba_ekf.driving import RandomDriver, profile_params

SIM = Path(__file__).resolve().parents[2] / 'mamba_ekf_sim'
sys.path.insert(0, str(SIM))
from mamba_ekf_sim.rosario_base import (DEG, STEER_JOINTS, WHEEL_JOINTS,  # noqa: E402
                                        AckermannCommander, HallSpeed, RosarioOdometry,
                                        RosarioParams, central_angle, cmd_to_ackermann,
                                        rosario_model_sdf, sample_rosario, steering_angles,
                                        wheel_setpoints)
sys.path.remove(str(SIM))

MODEL_SDF = SIM / 'models' / 'rosario_bot' / 'model.sdf'


# ------------------------------------------------------------------------ SDF
def test_sdf_has_four_driven_wheels_two_steered_and_parameters():
    p = RosarioParams(torque_max=33.0, mu_lat=0.55, mu_long=0.85, slip_lat=0.2,
                      steer_rate_max=0.3, base_mass=100.0, payload=20.0, imu_rate=140.0)
    root = ET.fromstring(rosario_model_sdf(p))
    model = root.find('model')
    assert model.get('name') == 'diff_bot'
    joints = {j.get('name'): j for j in model.findall('joint')}
    assert set(WHEEL_JOINTS + STEER_JOINTS) <= set(joints)
    inner = steering_angles(p.steer_max, p.wheelbase, p.track)[0]
    for j in STEER_JOINTS:
        lim = joints[j].find('axis/limit')
        assert float(lim.find('upper').text) == pytest.approx(inner + 0.01, rel=1e-5)
        assert float(lim.find('lower').text) == pytest.approx(-inner - 0.01, rel=1e-5)
    plugins = model.findall('plugin')
    drives = [pl for pl in plugins if pl.get('name').endswith('JointController')]
    assert sorted(pl.find('joint_name').text for pl in drives) == sorted(WHEEL_JOINTS)
    assert all(pl.find('use_force_commands').text == 'true' and
               float(pl.find('cmd_max').text) == 33.0 for pl in drives)
    steers = [pl for pl in plugins if pl.get('name').endswith('JointPositionController')]
    assert sorted(pl.find('joint_name').text for pl in steers) == sorted(STEER_JOINTS)
    assert all(pl.find('use_velocity_commands').text == 'true' and
               float(pl.find('cmd_max').text) == 0.3 for pl in steers)
    slip = next(pl for pl in plugins if pl.get('name').endswith('WheelSlip'))
    assert len(slip.findall('wheel')) == 4
    assert all(float(w.find('slip_compliance_lateral').text) == 0.2 for w in slip.findall('wheel'))
    assert any(pl.get('name').endswith('JointStatePublisher') for pl in plugins)
    assert 'DiffDrive' not in ET.tostring(root, encoding='unicode')
    frictions = model.findall('link/collision/surface/friction/ode')
    assert len(frictions) == 4
    assert all(f.find('mu').text == '0.55' and f.find('mu2').text == '0.85' and
               f.find('fdir1').text == '0 0 1' for f in frictions)
    base = next(link for link in model.findall('link') if link.get('name') == 'base_link')
    assert float(base.find('inertial/mass').text) == 120.0
    imu = base.find("sensor[@type='imu']")
    assert float(imu.find('update_rate').text) == 140.0
    # rolling resistance ends up in the wheel joint friction
    n_front, n_rear = p.normal_forces()
    fr = float(joints['rear_left_wheel_joint'].find('axis/dynamics/friction').text)
    assert fr == pytest.approx(p.gearbox_friction + p.rolling_resistance * n_rear * p.wheel_radius,
                               rel=1e-4)


def test_checked_in_model_is_the_nominal_robot():
    assert MODEL_SDF.read_text() == rosario_model_sdf(RosarioParams())


def test_normal_forces_balance_weight():
    p = RosarioParams(com_x=0.4)
    f, r = p.normal_forces()
    assert 2 * (f + r) == pytest.approx((p.base_mass + p.payload + 4 * p.wheel_mass) * 9.81)
    assert r > f                                    # mass towards the rear axle


# ------------------------------------------------------------------------ sampling
def test_sample_rosario_is_seeded_bounded_and_keeps_believed_constants():
    a, b, c = sample_rosario(5), sample_rosario(5), sample_rosario(6)
    assert a == b and a != c
    nominal = RosarioParams()
    for p in (sample_rosario(s) for s in range(50)):
        assert 1.58 <= p.wheelbase <= 1.66 and 1.15 <= p.track <= 1.45
        assert 0.0 <= p.payload <= 30.0 and 90.0 <= p.base_mass <= 130.0
        assert p.mu_lat <= p.mu_long
        assert abs(p.steer_offset_error) <= 1.0 * DEG and abs(p.steer_scale_error) <= 0.05
        assert (p.odom_wheelbase, p.odom_wheel_diameter, p.k_factor) == (1.6, 0.57, 0.95)
        assert p.hall_cpr == nominal.hall_cpr


# ------------------------------------------------------------------------ kinematics
def test_cmd_to_ackermann_forward_reverse_and_standstill():
    L, lo, hi = 1.6, -19 * DEG, 19 * DEG
    assert cmd_to_ackermann(1.0, 0.1, L, lo, hi, 0.1) == pytest.approx(math.atan(0.16))
    # reverse: same yaw-rate sign needs the opposite steering angle
    assert cmd_to_ackermann(-1.0, 0.1, L, lo, hi, 0.1) == pytest.approx(-math.atan(0.16))
    assert cmd_to_ackermann(1.0, 5.0, L, lo, hi, 0.1) == pytest.approx(hi)      # clipped
    assert cmd_to_ackermann(0.0, 0.0, L, lo, hi, 0.1, last_delta=0.2) == 0.2    # hold
    # near standstill: pre-steer as if at v_eps, in the commanded direction
    assert cmd_to_ackermann(0.0, 0.01, L, lo, hi, 0.1) == pytest.approx(math.atan(0.16))
    assert cmd_to_ackermann(-0.01, 0.01, L, lo, hi, 0.1) == pytest.approx(-math.atan(0.16))
    asym = cmd_to_ackermann(1.0, -5.0, L, -0.72, 0.58, 0.1)
    assert asym == pytest.approx(-0.72)


def test_steering_and_wheel_setpoints_are_consistent():
    L, B, r = 1.6, 1.3, 0.285
    delta = 0.2
    left, right = steering_angles(delta, L, B)
    assert left > delta > right > 0                  # inner wheel steers more
    assert central_angle(left, right, L, B) == pytest.approx(delta, abs=1e-9)
    assert steering_angles(0.0, L, B) == (0.0, 0.0)
    v = 1.0
    fl, fr, rl, rr = wheel_setpoints(v, delta, L, B, r)
    w = v * math.tan(delta) / L
    assert (rl + rr) / 2 * r == pytest.approx(v)
    assert (rr - rl) * r / B == pytest.approx(w)
    assert fr > fl > rl and fr > rr                  # front wheels on larger radii
    assert fl * r == pytest.approx(w * math.hypot(L / math.tan(delta) - B / 2, L))
    back = wheel_setpoints(-v, delta, L, B, r)
    assert all(b == pytest.approx(-f) for b, f in zip(back, (fl, fr, rl, rr)))


def test_commander_ramps_speed_and_rate_limits_steering():
    p = RosarioParams(accel_max=1.0, steer_rate_max=0.2)
    c = AckermannCommander(p)
    out = []
    for k in range(1, 101):
        c.command(0.01 * k, 1.0, 0.5)
        out.append(c.update(0.01 * k, 0.01))
    assert out[49][0] == pytest.approx(0.5)
    deltas = np.array([d for _, d in out])
    assert np.abs(np.diff(deltas)).max() <= 0.2 * 0.01 + 1e-12
    assert deltas[-1] == pytest.approx(0.2)          # 1 s at 0.2 rad/s, not yet at target
    for k in range(101, 400):
        c.update(0.01 * k, 0.01)
    assert c.v < 1.0                                 # command timed out -> stopping


# ------------------------------------------------------------------------ odometry
def test_hall_speed_quantised_estimate_and_timeout():
    h = HallSpeed(48, 0.2, 0.5)
    omega = 2 * math.pi * 30 / 60                    # 30 rpm
    for k in range(1000):
        h.update(k * 0.002, omega * k * 0.002)
    assert h.rpm(2.0) == pytest.approx(30.0, rel=0.05)
    slow = HallSpeed(48, 0.2, 0.5)                    # 5 rpm: 4 edges/s, period mode
    omega = 2 * math.pi * 5 / 60
    for k in range(2500):
        slow.update(k * 0.002, omega * k * 0.002)
    assert slow.rpm(5.0) == pytest.approx(5.0, rel=0.25)
    crawl = HallSpeed(48, 0.2, 0.5)                   # 1 rpm: edges 1.25 s apart -> reads 0
    for k in range(2500):
        crawl.update(k * 0.002, 2 * math.pi / 60 * k * 0.002)
    assert crawl.rpm(5.0) == 0.0
    assert h.rpm(3.0) == 0.0                          # no edge for 1 s


def _drive_odom(p, v, delta_true, seconds=5.0, reverse=False):
    odo = RosarioOdometry(p)
    odo.set_direction(-1.0 if reverse else 1.0)
    omega = abs(v) / p.wheel_radius * (-1 if reverse else 1)
    out = []
    for k in range(int(seconds / 0.002) + 1):
        t = k * 0.002
        a = omega * t
        if odo.update(t, a, a, delta_true):
            out.append((t, odo.v, odo.w, odo.bearing))
    return odo, np.array(out)


def test_rosario_odometry_reproduces_dataset_pipeline():
    p = RosarioParams(wheel_radius=0.285)
    odo, out = _drive_odom(p, 1.2, 0.1)
    assert np.diff(out[:, 0]).mean() == pytest.approx(0.1, abs=1e-3)          # 10 Hz
    v = out[20:, 1]
    rpm = v * 60 / (math.pi * 0.57)
    assert np.allclose(rpm * 2, np.round(rpm * 2), atol=1e-9)                  # integer rpm, averaged
    assert v.mean() == pytest.approx(1.2, abs=0.02)
    # bearing: integer units, 0.2 deg each, +5.67 offset, positive = right
    assert out[-1, 3] == round(-math.degrees(0.1) / 0.2 - 5.67)
    delta_b = -math.radians((out[-1, 3] + 5.67) * 0.2)
    assert out[-1, 2] == pytest.approx(out[-1, 1] / 1.6 * math.tan(0.95 * delta_b))
    assert odo.yaw == pytest.approx(sum(out[:, 2]) * 0.1)


def test_rosario_odometry_errors_reverse_and_outliers():
    # true radius 2 % larger than believed: odometry reads 2 % short
    p = RosarioParams(wheel_radius=0.285 * 1.02)
    _, out = _drive_odom(p, 1.0, 0.0)
    assert out[20:, 1].mean() == pytest.approx(1.0 / 1.02, abs=0.02)
    # reverse: speed sign from the motor direction flag, yaw-rate sign follows
    _, back = _drive_odom(RosarioParams(), -1.0, 0.1, reverse=True)
    assert back[20:, 1].mean() < -0.9 and (back[20:, 2] < 0).all()
    # steering offset error shows as a yaw-rate bias when driving straight
    _, off = _drive_odom(RosarioParams(steer_offset_error=1.0 * DEG), 1.0, 0.0)
    assert off[20:, 2].mean() == pytest.approx(
        -1.0 / 1.6 * math.tan(0.95 * math.radians((round(-1 / 0.2 - 5.67) + 5.67) * 0.2)),
        rel=0.05)
    odo = RosarioOdometry(RosarioParams())
    assert odo.rpm_reading(40.0, 41.0) == 40.5
    assert odo.rpm_reading(40.0, 90.0) == 40.0
    assert odo.rpm_reading(80.0, 90.0) == 40.0       # both outliers: previous value


# ------------------------------------------------------------------------ driving profile
def test_rosario_profile_drives_rows_and_reversing_headland_turns():
    p = profile_params('rosario')
    p.arena_half = 50.0
    d = RandomDriver(p, seed=1)
    pose = (0.0, 0.0, 0.0)
    dt, cmds, poses = 0.05, [], []
    for k in range(int(600 / dt)):
        v, w = d.command(k * dt, pose)
        x, y, yaw = pose
        pose = (x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw + w * dt)
        cmds.append((v, w))
        poses.append(pose)
    cmds, poses = np.array(cmds), np.array(poses)
    assert (cmds[:, 0] < -0.2).any()                  # reverses in headland turns
    assert cmds[:, 0].max() <= p.row_speed_max + 3 * p.row_speed_wander + 1e-9   # + throttle wander
    moving = np.abs(cmds[:, 0]) > 0.3
    curvature = np.abs(cmds[moving, 1] / cmds[moving, 0])
    assert np.percentile(curvature, 99) <= math.tan(19 * DEG) / 1.6 * 1.05    # Ackermann-feasible
    assert np.abs(poses[:, :2]).max() < 50.0         # stays in the arena
    heading_x = np.cos(poses[:, 2])
    assert (heading_x > 0.95).mean() > 0.25 and (heading_x < -0.95).mean() > 0.25   # both ways
    # the random profiles are unchanged by the new mode
    assert profile_params('nominal').mode == 'random'
