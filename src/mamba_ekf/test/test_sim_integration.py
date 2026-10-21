"""Glue to the Gazebo simulation: IMU planarisation, slip-zone labels, driver."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import make_recording

from mamba_ekf.driving import DriveParams, RandomDriver
from mamba_ekf.imu import GRAVITY, has_orientation, planar_imu
from mamba_ekf.localizer import Localizer
from mamba_ekf.world import in_slip_zone, label_slip_zones, merge_labels, slip_zone_labels


def quat(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return NS(x=sr * cp * cy - cr * sp * sy, y=cr * sp * cy + sr * cp * sy,
              z=cr * cp * sy - sr * sp * cy, w=cr * cp * cy + sr * sp * sy)


def vec(x, y, z):
    return NS(x=x, y=y, z=z)


@pytest.mark.parametrize('pitch', [-0.3, 0.0, 0.2])
def test_planar_imu_removes_gravity_on_slopes(pitch):
    # at rest on a slope the accelerometer reads R^T (0, 0, g)
    f = vec(-GRAVITY * np.sin(pitch), 0.0, GRAVITY * np.cos(pitch))
    w, a = planar_imu(quat(0.0, pitch, 1.0), vec(0, 0, 0.3), f)
    assert a == pytest.approx(0.0, abs=1e-9)
    assert w == pytest.approx(0.3 / np.cos(pitch))
    # forward acceleration along the slope survives
    _, a = planar_imu(quat(0.0, pitch, 1.0), vec(0, 0, 0), vec(f.x + 0.5, 0, f.z))
    assert a == pytest.approx(0.5)


def test_planar_imu_without_attitude_is_raw():
    w, a = planar_imu(None, vec(0, 0, 0.1), vec(1.2, 0, 9.8))
    assert (w, a) == (0.1, 1.2)
    assert planar_imu(quat(0, 0.2, 0), vec(0, 0, 0.1), vec(1.2, 0, 9.8), compensate=False) == (
        0.1, 1.2)
    assert not has_orientation(NS(x=0, y=0, z=0, w=0))
    assert not has_orientation(quat(0, 0, 0), [-1.0] + [0.0] * 8)


ZONE = {'x': 10.0, 'y': 0.0, 'yaw': np.pi / 2, 'size': 8.0, 'mu': 0.05}


def test_slip_zone_footprint_is_rotated_box():
    # yaw 90 deg: the 8 m edge runs along y, the 4 m edge along x
    assert in_slip_zone(10.0, 3.9, ZONE) and not in_slip_zone(10.0, 4.1, ZONE)
    assert in_slip_zone(11.9, 0.0, ZONE) and not in_slip_zone(12.1, 0.0, ZONE)
    assert in_slip_zone(12.1, 0.0, ZONE, margin=0.2)


def test_slip_zone_labels_debounce_edge_flicker():
    t = np.arange(0.0, 30.0, 0.1)
    x = np.where((t > 10) & (t < 20), 10.0, 0.0)
    x[(t > 14) & (t < 14.5)] = 0.0                          # brief exit: same visit
    gt = np.stack([x, np.zeros_like(t), np.zeros_like(t)], axis=1)
    lt, names, types = slip_zone_labels(t, gt, [ZONE], min_gap=1.0)
    rec = make_recording(duration=30.0)
    rec.label_t, rec.labels, rec.label_types = lt, names, types
    (name, start, end), = rec.label_intervals()
    assert name == 'slip_zone_0' and start == pytest.approx(10.1) and end == pytest.approx(20.0)
    assert rec.event_types() == {'slip_zone_0': 'wheel_slip'}
    assert len(slip_zone_labels(t, gt, [ZONE], min_gap=0.1)[0]) > len(lt)


def test_slip_labels_merge_with_injected_labels():
    rec = make_recording(duration=40.0)
    rec.label_t = np.array([0.0, 5.0, 8.0, 40.0])
    rec.labels = np.array(['', 'g', '', ''])
    rec.label_types = np.array(['', 'gps_bias', '', ''])
    rec.gt[:, 0] = np.where((rec.gt_t > 6) & (rec.gt_t < 12), 10.0, 0.0)
    rec.gt[:, 1] = 0.0
    assert label_slip_zones(rec, {'slip_zones': [ZONE]}) == 1
    got = {n: (round(s, 1), round(e, 1)) for n, s, e in rec.label_intervals()}
    assert got['g'] == (5.0, 8.0) and got['slip_zone_0'][0] == pytest.approx(6.0, abs=0.1)
    assert rec.event_types() == {'g': 'gps_bias', 'slip_zone_0': 'wheel_slip'}
    empty = merge_labels(make_recording(duration=5.0), np.zeros(0), np.zeros(0, str),
                         np.zeros(0, str))
    assert empty.label_intervals() == []


def test_driver_respects_limits_and_is_seeded():
    p = DriveParams()
    cmds = []
    d = RandomDriver(p, seed=3)
    for t in np.arange(0.0, 120.0, 0.05):
        cmds.append(d.command(t))
    cmds = np.array(cmds)
    assert cmds[:, 0].max() <= p.v_max + 1e-9 and np.abs(cmds[:, 1]).max() <= p.w_max + 1e-9
    assert np.abs(np.diff(cmds[:, 0])).max() <= p.accel_max * 0.05 + 1e-9
    assert len(np.unique(cmds[:, 0].round(2))) > 20                  # explores speeds
    again = RandomDriver(p, seed=3)
    assert np.allclose([again.command(t) for t in np.arange(0.0, 120.0, 0.05)], cmds)


def test_driver_stays_in_arena():
    p = DriveParams(arena_half=50.0, margin=10.0)
    d = RandomDriver(p, seed=1)
    x = y = yaw = 0.0
    dt, reach = 0.05, 0.0
    for t in np.arange(0.0, 900.0, dt):                    # unicycle under the commands
        v, w = d.command(t, (x, y, yaw))
        yaw += w * dt
        x, y = x + v * np.cos(yaw) * dt, y + v * np.sin(yaw) * dt
        reach = max(reach, abs(x), abs(y))
    assert 0.0 < reach < 50.0


def test_gps_with_empty_covariance_uses_nominal_noise():
    a, b = Localizer(), Localizer()
    for loc in (a, b):
        loc.on_gps(12.97, 77.59)
        loc.on_imu(0.0, 0.0, 0.0)
        loc.on_imu(0.1, 0.0, 0.0)
    ra = a.on_gps(12.97001, 77.59, cov=np.zeros((2, 2)))
    rb = b.on_gps(12.97001, 77.59, cov=None)
    assert np.allclose(ra.R, rb.R) and np.allclose(a.ekf.x, b.ekf.x)
