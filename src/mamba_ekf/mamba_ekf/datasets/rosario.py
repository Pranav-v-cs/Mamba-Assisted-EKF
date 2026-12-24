"""Convert Rosario dataset sequences into Recording .npz files, without ROS.

The Rosario dataset (Pire et al., IJRR 2019, https://doi.org/10.1177/0278364919841437;
data at http://fs01.cifasis-conicet.gov.ar:90/~robot_desmalezador/robot/) was recorded
by CIFASIS's weed-removal robot in a soybean field. Sensors and topics in the v1 ROS1
bags (written by CIFASIS/dataset-processing create_bagfile.py):

    /imu        sensor_msgs/Imu        140 Hz  LSM6DS0, no orientation (cov[0] = -1)
    /odom       nav_msgs/Odometry       10 Hz  rear-wheel hall sensors + steering
                                               encoder, Ackermann model (L = 1.6 m)
    /gps/fix    sensor_msgs/NavSatFix    5 Hz  Emlid Reach RTK; GGA quality 4 (fixed)
                                               and 5 (float) both map to status 2
    /gps/vel    geometry_msgs/TwistStamped     RMC ground speed (unused)
    tf_static   tf2_msgs/TFMessage             base_link -> imu / gps extrinsics
    /stereo/{left,right}/image_raw, camera_info   never deserialized here

There are no commanded velocities: the robot was driven with a radio remote and only
the measured motor speeds were logged. ``--cmd-source`` chooses a fallback (see
``pseudo_commands``); the default writes no commands, and then no model features.

What the converter makes of it:

* IMU -> (yaw rate, forward accel) in base_link. The IMU frame is rotated by the
  per-sequence extrinsic from tf_static (checked against gravity; the inverse
  convention, or an estimate from the data, is used if it does not fit). With no
  attitude in the messages, gravity is removed with a zero-phase low-pass estimate of
  the gravity direction (specific force minus the wheel-odometry acceleration), and the
  result goes through the same formulas as mamba_ekf.imu.planar_imu.
* RTK -> ground truth only. Fixes with status below ``min_fix_status`` and position
  jumps are dropped (gt has gaps there; metrics only score gt samples). Heading: the
  RTK track direction while moving, corrected for the antenna lever arm and for
  reversing (wheel-odometry sign), fused with the integrated gyro (the gyro carries the
  heading through slow or stationary periods; the RTK track removes its drift). The
  position is moved from the antenna to base_link with that heading.
* A degraded consumer-grade GPS for the filter is synthesised from the ground truth
  (white noise + Gauss-Markov bias, configurable rate, seeded).
* Optional ``wheel_slip_natural`` labels where wheel-odometry speed disagrees with the
  RTK speed for long enough. Note the dataset's known issue: wheel odometry is wrong
  while the robot is pushed by hand, and active braking reads as reversing; both show
  up as such events.

    scripts/py.sh rosario_to_npz sequence01.bag -o data/rosario --rate 20
    scripts/py.sh rosario_to_npz sequence03.bag --cmd-source wheel --gps-std 2.0

Split downloads (sequenceXX.bag.00, .01, ...) must be joined first with
``cat sequenceXX.bag.* > sequenceXX.bag``; compressed chunks need no ``rosbag
decompress`` (rosbags reads bz2/lz4). Needs the pure-Python ``rosbags`` package only
for reading bags; the conversion functions below work on plain arrays.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mamba_ekf.geo import EARTH_RADIUS
from mamba_ekf.imu import GRAVITY
from mamba_ekf.recording import LABEL_SEP, Recording

SLIP_TYPE = 'wheel_slip_natural'
YAW_FAULT_TYPE = 'wheel_yaw_natural'
STATUS_GBAS_FIX = 2     # NavSatStatus.STATUS_GBAS_FIX: RTK fixed or float in these bags

PRESETS = {
    # Rosario v1 (2019), as written by create_bagfile.py
    'v1': {'imu': '/imu', 'odom': '/odom', 'fix': '/gps/fix',
           'tf': ('/tf_static', 'tf_static'), 'imu_frame': 'imu', 'gps_frame': 'gps'},
    # Rosario v2 (2025): base bag + *_odom_fix.bag add-on (pass both bags). No tf in the
    # bags (extrinsics come as a URDF): pass --imu-rotation / --lever-arm or let the
    # rotation be estimated. reach_1 (M1) lost RTK fix for minutes; reach_2 is an M2.
    'v2': {'imu': '/realsense/imu', 'odom': '/odom_fix', 'fix': '/reach_2/fix',
           'tf': ('/tf_static', 'tf_static'), 'imu_frame': '', 'gps_frame': ''},
}


# ------------------------------------------------------------------ containers
@dataclass
class RosarioStreams:
    """Raw streams of one sequence, as read from the bag (times [s])."""
    imu_t: np.ndarray
    gyro: np.ndarray              # (N, 3) rad/s, IMU frame
    accel: np.ndarray             # (N, 3) m/s^2, IMU frame
    wheel_t: np.ndarray
    wheel: np.ndarray             # (M, 2) v [m/s], w [rad/s] in base_link
    fix_t: np.ndarray
    fix: np.ndarray               # (K, 2) lat, lon [deg]
    fix_status: np.ndarray        # (K,) NavSatStatus
    imu_quat: np.ndarray | None = None    # base_link -> imu (x, y, z, w) from tf
    lever_arm: np.ndarray | None = None   # GPS antenna (x, y) in base_link [m]
    name: str = ''


def deduplicate(streams: RosarioStreams) -> tuple[RosarioStreams, dict]:
    """Sort each stream by time and keep the last of samples sharing a timestamp. The
    real v1 /odom has repeated stamps, and a zero time step turns derivatives (and then
    the gravity low-pass) into NaN."""
    from dataclasses import replace

    def last_unique(t, *cols):
        t = np.asarray(t, float)
        order = np.argsort(t, kind='stable')
        t = t[order]
        keep = np.append(np.diff(t) > 0, True) if len(t) else np.zeros(0, bool)
        return (t[keep], *[np.asarray(c)[order][keep] for c in cols]), int((~keep).sum())

    (imu_t, gyro, accel), n_imu = last_unique(streams.imu_t, streams.gyro, streams.accel)
    (wheel_t, wheel), n_wheel = last_unique(streams.wheel_t, streams.wheel)
    (fix_t, fix, status), n_fix = last_unique(streams.fix_t, streams.fix, streams.fix_status)
    return (replace(streams, imu_t=imu_t, gyro=gyro, accel=accel, wheel_t=wheel_t,
                    wheel=wheel, fix_t=fix_t, fix=fix, fix_status=status),
            {'duplicates_dropped': {'imu': n_imu, 'wheel': n_wheel, 'fix': n_fix}})


@dataclass
class ConversionConfig:
    imu_rotation: tuple | None = None   # (x, y, z, w) base_link -> imu; overrides tf
    lever_arm: tuple | None = None      # (x, y) [m]; overrides tf
    gravity: str = 'lowpass'            # 'lowpass' | 'none'
    gravity_tau: float = 2.0            # [s] gravity-direction low-pass time constant
    min_fix_status: int = STATUS_GBAS_FIX
    max_rtk_speed: float = 3.0          # [m/s] faster jumps between fixes are rejected
    heading_min_speed: float = 0.3      # [m/s] RTK track heading used above this
    heading_window: float = 30.0        # [s] running mean of the gyro-to-track offset
    # The v1 odometry's direction comes from a motor-direction flag that is wrong for
    # long stretches (it reports reversing for 40-65% of some sequences while the RTK
    # track and gyro show forward driving). True: take the sign of travel from the RTK
    # track vs the gyro heading and apply it to wheel v and w (magnitudes untouched).
    fix_direction: bool = True
    direction_window: float = 30.0      # [s] window of the drift-tolerant offset estimate
    gps_rate: float = 1.0               # [Hz] degraded GPS
    gps_std: float = 1.5                # [m] white noise per axis
    gps_bias_std: float = 1.0           # [m] Gauss-Markov bias per axis
    gps_bias_tau: float = 60.0          # [s]
    seed: int = 0
    slip_labels: bool = True
    slip_abs: float = 0.15              # [m/s]
    slip_rel: float = 0.3               # fraction of RTK speed
    slip_min_duration: float = 1.0      # [s]
    # Turn-rate faults: v1 odometry's yaw rate often has the wrong sign or size in
    # turns (direction flag, steering encoder). Labelled where it disagrees with the
    # RTK/gyro reference yaw rate by more than max(yaw_abs, yaw_rel |w_true|).
    yaw_labels: bool = True
    yaw_abs: float = 0.05               # [rad/s]
    yaw_rel: float = 0.5                # fraction of the reference yaw rate
    yaw_min_duration: float = 0.5       # [s]
    yaw_smooth: float = 0.3             # [s] smoothing of both yaw rates before comparing
    cmd_source: str = 'none'            # 'none' | 'absent' | 'wheel' | 'gt'
    cmd_tau: float = 0.5                # [s] smoothing of the 'wheel' pseudo-command
    info: dict = field(default_factory=dict)   # filled by convert()


# ------------------------------------------------------------------- geometry
def quat_to_matrix(q) -> np.ndarray:
    """Rotation matrix of quaternion (x, y, z, w)."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def to_enu(lat, lon, datum) -> np.ndarray:
    """(east, north) [m] about ``datum`` (lat, lon); same projection as geo.LocalENU."""
    lat0, lon0 = np.radians(datum)
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([(lon - lon0) * np.cos(lat0) * EARTH_RADIUS,
                            (lat - lat0) * EARTH_RADIUS])


def from_enu(xy, datum) -> np.ndarray:
    lat0, lon0 = np.radians(datum)
    xy = np.atleast_2d(xy)
    lat = lat0 + xy[:, 1] / EARTH_RADIUS
    lon = lon0 + xy[:, 0] / (EARTH_RADIUS * np.cos(lat0))
    return np.degrees(np.column_stack([lat, lon]))


def smooth(t, x, tau, zero_phase=True):
    """First-order low-pass of samples ``x`` at (possibly irregular) times ``t``;
    forward-backward when ``zero_phase`` (offline use: no lag)."""
    x = np.asarray(x, dtype=float)
    if tau <= 0 or len(x) < 2:
        return x.copy()

    def run(tt, xx):
        out = np.empty_like(xx)
        out[0] = xx[0]
        alpha = 1.0 - np.exp(-np.abs(np.diff(tt)) / tau)
        for k in range(1, len(xx)):
            out[k] = out[k - 1] + alpha[k - 1] * (xx[k] - out[k - 1])
        return out

    y = run(t, x)
    return run(t[::-1], y[::-1])[::-1] if zero_phase else y


def wheel_acceleration(wheel_t, wheel_v, at_t, tau=0.3):
    """Longitudinal acceleration from wheel odometry, interpolated at ``at_t``."""
    if wheel_t is None or len(wheel_t) < 3:
        return np.zeros(len(at_t))
    v = smooth(wheel_t, wheel_v, tau)
    return np.interp(at_t, wheel_t, np.gradient(v, wheel_t))


# ------------------------------------------------------------------------ IMU
def imu_to_base_rotation(accel, quat=None, imu_t=None, wheel_t=None, wheel_v=None,
                         min_vertical: float = 0.8) -> tuple[np.ndarray, str]:
    """Matrix R with v_base = R @ v_imu, and how it was obtained.

    TF's base_link -> imu rotation maps IMU vectors into base_link. The median specific
    force must then point up (z > ``min_vertical`` g); if not, the inverse is tried
    (convention mix-ups), then the rotation is estimated from the data: z from gravity,
    x as the horizontal direction best correlated with wheel-odometry acceleration.
    """
    f = np.median(accel, axis=0)
    if quat is not None:
        R = quat_to_matrix(quat)
        for cand, how in ((R, 'tf'), (R.T, 'tf_inverse')):
            if (cand @ f)[2] > min_vertical * GRAVITY:
                return cand, how
    z = f / np.linalg.norm(f)
    horiz = accel - np.outer(accel @ z, z)
    x = None
    if imu_t is not None and wheel_t is not None and len(wheel_t) > 3:
        a_w = wheel_acceleration(wheel_t, wheel_v, imu_t)
        a_w = a_w - a_w.mean()
        d = (horiz - horiz.mean(axis=0)).T @ a_w
        if np.linalg.norm(d) > 1e-9:
            x = d / np.linalg.norm(d)
    if x is None:                       # no motion to go by: keep the IMU's own x axis
        x = np.array([1.0, 0, 0]) - z[0] * z
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([0, 1.0, 0])
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(z, x), z]), 'estimated'


def planar_imu_series(imu_t, gyro, accel, wheel_t=None, wheel_v=None,
                      gravity: str = 'lowpass', tau: float = 2.0) -> np.ndarray:
    """(yaw rate, gravity-compensated forward accel) per sample, from base_link-frame
    gyro/accel without an attitude estimate.

    'lowpass': the gravity direction in the body frame (row 2 of R_body->world) is the
    zero-phase low-pass of (specific force - wheel acceleration along x); then the
    formulas of mamba_ekf.imu.planar_imu apply. Constant accelerometer bias is removed
    along with gravity. 'none': raw (w_z, f_x).
    """
    gyro, accel = np.asarray(gyro, float), np.asarray(accel, float)
    if gravity == 'none':
        return np.column_stack([gyro[:, 2], accel[:, 0]])
    if gravity != 'lowpass':
        raise ValueError(f'unknown gravity mode {gravity!r}')
    lin = accel.copy()
    lin[:, 0] -= wheel_acceleration(wheel_t, wheel_v, imu_t)
    g = np.column_stack([smooth(imu_t, lin[:, k], tau) for k in range(3)])
    r2 = g / np.linalg.norm(g, axis=1, keepdims=True)          # = R[2, :]
    r20 = r2[:, 0]
    roll = np.arctan2(r2[:, 1], r2[:, 2])
    cos_pitch = np.maximum(np.sqrt(np.maximum(0.0, 1.0 - r20 ** 2)), 1e-3)
    yaw_rate = (gyro[:, 1] * np.sin(roll) + gyro[:, 2] * np.cos(roll)) / cos_pitch
    return np.column_stack([yaw_rate, accel[:, 0] - GRAVITY * r20])


# ------------------------------------------------------------- ground truth
def _reject_jumps(t, xy, max_speed):
    keep = np.ones(len(t), dtype=bool)
    last = 0
    for k in range(1, len(t)):
        dt = max(t[k] - t[last], 1e-3)
        if np.hypot(*(xy[k] - xy[last])) > max_speed * dt + 0.05:
            keep[k] = False
        else:
            last = k
    return keep


def _central_velocity(t, xy, max_dt=1.0):
    """Central-difference velocity; NaN where a neighbour is missing or too far."""
    v = np.full_like(xy, np.nan)
    if len(t) < 3:
        return v
    dt = t[2:] - t[:-2]
    ok = dt <= 2 * max_dt
    v[1:-1][ok] = (xy[2:] - xy[:-2])[ok] / dt[ok, None]
    return v


def integrate(t, rate):
    return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])


def running_median(t, x, window):
    """Median of ``x`` over samples within +-window/2 of each time (centred)."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    if window <= 0 or len(x) < 2:
        return x.copy()
    lo = np.searchsorted(t, t - window / 2, side='left')
    hi = np.searchsorted(t, t + window / 2, side='right')
    return np.array([np.median(x[a:b]) for a, b in zip(lo, hi)])


def travel_direction(fix_t, fix, fix_status, datum, imu_t, imu_wz, at_t,
                     min_fix_status=STATUS_GBAS_FIX, window=30.0, min_speed=0.3,
                     step=0.5):
    """Sign of travel (+1 forward, -1 reverse) at ``at_t`` from the RTK track direction
    vs the integrated gyro heading, without trusting the odometry's direction.

    Moving forward the track direction minus the gyro heading is a slowly drifting
    offset c; reversing it is c + pi. A running mean of the doubled angle over
    ``window`` seconds gives c up to pi, tolerant of gyro drift; of the two hypotheses
    the one under which the robot drives forward most of the time is taken. Where the
    robot is not moving the last decided sign is held.
    """
    ok = np.asarray(fix_status) >= min_fix_status
    t = np.asarray(fix_t, float)[ok]
    xy = to_enu(np.asarray(fix)[ok, 0], np.asarray(fix)[ok, 1], datum)
    grid = np.arange(t[0] + 1.0, t[-1] - 1.0, step)
    if len(grid) < 3:
        return np.ones(len(at_t))
    d = np.column_stack([np.interp(grid + 1.0, t, xy[:, k]) - np.interp(grid - 1.0, t, xy[:, k])
                         for k in range(2)])
    moving = np.hypot(d[:, 0], d[:, 1]) > 2.0 * min_speed
    off = np.arctan2(d[:, 1], d[:, 0]) - np.interp(grid, imu_t, integrate(imu_t, imu_wz))
    z = np.where(moving, np.exp(2j * off), 0.0)
    k = max(1, int(round(window / step)))
    c = np.angle(np.convolve(z, np.ones(k), 'same')) / 2.0
    fwd = np.cos(off - c) > 0
    if moving.any() and fwd[moving].mean() < 0.5:
        fwd = ~fwd
    sign = np.where(fwd, 1.0, -1.0)
    idx = np.flatnonzero(moving)
    if not len(idx):
        return np.ones(len(at_t))
    held = sign[idx][np.clip(np.searchsorted(grid[idx], grid, side='right') - 1, 0, None)]
    j = np.clip(np.searchsorted(grid, at_t), 0, len(grid) - 1)
    return held[j]


def running_circular_mean(t, ang, window, weights=None):
    """(Weighted) mean direction of ``ang`` over samples within +-window/2 of each time."""
    t, ang = np.asarray(t, float), np.asarray(ang, float)
    if window <= 0 or len(ang) < 2:
        return ang.copy()
    wt = np.ones(len(ang)) if weights is None else np.asarray(weights, float)
    c = np.concatenate([[0], np.cumsum(wt * np.cos(ang))])
    s = np.concatenate([[0], np.cumsum(wt * np.sin(ang))])
    lo = np.searchsorted(t, t - window / 2, side='left')
    hi = np.searchsorted(t, t + window / 2, side='right')
    return np.arctan2(s[hi] - s[lo], c[hi] - c[lo])


def rtk_ground_truth(fix_t, fix, fix_status, imu_t, imu_wz, wheel_t=None, wheel_v=None,
                     lever_arm=(0.0, 0.0), min_fix_status=STATUS_GBAS_FIX,
                     max_speed=3.0, heading_min_speed=0.3, heading_window=30.0):
    """Base_link ground truth (gt_t, gt [x, y, yaw], datum, info) from RTK fixes.

    x, y: local ENU [m] about ``datum`` = the first accepted fix (lat, lon). Fixes below
    ``min_fix_status`` or implying more than ``max_speed`` are excluded.

    Yaw = integrated gyro + an offset taken from the RTK track direction while moving.
    The offset only has to follow the gyro's bias drift, so it is a speed-weighted
    running mean over ``heading_window`` seconds (the 5 Hz track direction is far too
    noisy sample by sample). The mean is taken of the doubled angle, which is the same
    driving forward or reversing, so the wheel odometry's direction is not needed (it is
    unreliable in Rosario v1); of the two resulting branches the one under which the
    robot drives forward most of the time is kept. ``wheel_t``/``wheel_v`` are unused and
    kept for compatibility.
    """
    fix_t, fix = np.asarray(fix_t, float), np.asarray(fix, float)
    ok = np.asarray(fix_status) >= min_fix_status
    info = {'fixes': int(len(fix_t)), 'below_min_status': int((~ok).sum())}
    if ok.sum() < 3:
        raise ValueError(f'only {int(ok.sum())} RTK fixes with status >= {min_fix_status}')
    t, ll = fix_t[ok], fix[ok]
    datum = ll[0].copy()
    ant = to_enu(ll[:, 0], ll[:, 1], datum)
    keep = _reject_jumps(t, ant, max_speed)
    info['jumps_rejected'] = int((~keep).sum())
    t, ant = t[keep], ant[keep]

    lx, ly = float(lever_arm[0]), float(lever_arm[1])
    w = np.interp(t, imu_t, imu_wz)
    vel = _central_velocity(t, ant)
    speed = np.nan_to_num(np.hypot(vel[:, 0], vel[:, 1]))
    moving = speed > heading_min_speed
    psi = np.interp(t, imu_t, integrate(imu_t, imu_wz))    # gyro heading, arbitrary start
    info['moving_fraction'] = float(moving.mean())
    if moving.sum() >= 1:
        tm, wgt = t[moving], speed[moving]
        sgn = np.ones(moving.sum())
        for _ in range(2):       # pass 1 assumes forward; pass 2 uses its direction
            # antenna velocity in the body frame is (v_fwd - w ly, w lx): the track
            # leads the heading by beta, plus pi when reversing
            lat = w[moving] * lx
            fwd = sgn * np.sqrt(np.maximum(wgt ** 2 - lat ** 2, 0.0))
            track = np.arctan2(vel[moving, 1], vel[moving, 0]) - np.arctan2(lat, np.abs(fwd))
            off = track - psi[moving]
            off2 = running_circular_mean(tm, 2.0 * off, heading_window, weights=wgt)
            c = np.unwrap(off2) / 2.0                     # offset up to pi, continuous
            fwd_mask = np.cos(off - c) > 0
            if np.average(fwd_mask, weights=wgt) < 0.5:
                c, fwd_mask = c + np.pi, ~fwd_mask
            sgn = np.where(fwd_mask, 1.0, -1.0)
        info['reversing_fraction_rtk'] = float(np.average(~fwd_mask, weights=wgt))
        yaw = wrap(psi + np.interp(t, tm, c))
    else:
        yaw = wrap(psi)
        info['warning'] = 'robot never moved: yaw is gyro-relative'
    c, s = np.cos(yaw), np.sin(yaw)
    base = ant - np.column_stack([c * lx - s * ly, s * lx + c * ly])
    info['gt_samples'] = int(len(t))
    return t, np.column_stack([base, yaw]), datum, info


def forward_speed(gt_t, gt, at_t=None, max_gap=0.6):
    """Signed forward speed from ground-truth positions and yaw; NaN across gaps."""
    vel = _central_velocity(gt_t, gt[:, :2], max_dt=max_gap)
    v = vel[:, 0] * np.cos(gt[:, 2]) + vel[:, 1] * np.sin(gt[:, 2])
    if at_t is None:
        return v
    return _interp_with_gaps(at_t, gt_t, v, max_gap)


def _interp_with_gaps(at_t, t, x, max_gap):
    good = np.isfinite(x)
    t, x = t[good], x[good]
    if len(t) < 2:
        return np.full(len(at_t), np.nan)
    out = np.interp(at_t, t, x)
    idx = np.clip(np.searchsorted(t, at_t), 1, len(t) - 1)
    gap = np.minimum(np.abs(at_t - t[idx - 1]), np.abs(t[idx] - at_t))
    out[(gap > max_gap) | (at_t < t[0] - max_gap) | (at_t > t[-1] + max_gap)] = np.nan
    return out


# --------------------------------------------------------------- degraded GPS
def degrade_gps(gt_t, gt_xy, datum, rate=1.0, std=1.5, bias_std=1.0, bias_tau=60.0,
                seed=0, max_gap=0.5):
    """Consumer-grade fixes from the ground truth: per-axis white noise ``std`` plus a
    first-order Gauss-Markov bias (stationary std ``bias_std``, time constant
    ``bias_tau``). No output inside ground-truth gaps. Returns gps_t, gps (lat, lon),
    gps_cov (2x2 [m^2], white + bias variance), gps_status (0 = fix)."""
    rng = np.random.default_rng(seed)
    t = np.arange(gt_t[0], gt_t[-1], 1.0 / rate)
    xy = np.column_stack([_interp_with_gaps(t, gt_t, gt_xy[:, k], max_gap)
                          for k in range(2)])
    a = np.exp(-1.0 / (rate * bias_tau)) if bias_tau > 0 else 0.0
    bias = np.empty((len(t), 2))
    b = rng.normal(0, bias_std, 2)
    for k in range(len(t)):
        bias[k] = b
        b = a * b + np.sqrt(1 - a * a) * rng.normal(0, bias_std, 2)
    noisy = xy + bias + rng.normal(0, std, xy.shape)
    good = np.all(np.isfinite(xy), axis=1)
    t, noisy = t[good], noisy[good]
    cov = np.tile(np.eye(2) * (std ** 2 + bias_std ** 2), (len(t), 1, 1))
    return t, from_enu(noisy, datum), cov, np.zeros(len(t), dtype=int)


# ------------------------------------------------------------- slip labels
def natural_slip_labels(wheel_t, wheel_v, v_true, abs_thr=0.15, rel_thr=0.3,
                        min_duration=1.0, name='natural_slip'):
    """Labels (label_t, labels, label_types) where |wheel_v - v_true| exceeds
    max(abs_thr, rel_thr |v_true|) for at least ``min_duration``; v_true NaN (no ground
    truth) never labels. Each event gets its own name ``natural_slip_<k>``."""
    wheel_t = np.asarray(wheel_t)
    err = np.abs(np.asarray(wheel_v) - v_true)
    bad = np.nan_to_num(err, nan=0.0) > np.maximum(abs_thr, rel_thr * np.abs(np.nan_to_num(v_true)))
    names = np.full(len(wheel_t), '', dtype=object)
    k = 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        if wheel_t[stop - 1] - wheel_t[start] >= min_duration:
            k += 1
            names[start:stop] = f'{name}_{k}'
    types = np.where(names != '', SLIP_TYPE, '')
    return wheel_t.copy(), names.astype(str), types.astype(str)


def natural_yaw_labels(wheel_t, wheel_w, gt_t, gt_yaw, abs_thr=0.05, rel_thr=0.5,
                       min_duration=0.5, tau=0.3, name='natural_yaw'):
    """Labels where the odometry turn rate disagrees with the reference turn rate
    (gradient of the ground-truth heading) by more than max(abs_thr, rel_thr |w_true|)
    for at least ``min_duration``. Both rates are smoothed over ``tau`` first so encoder
    steps and timing jitter do not label."""
    wheel_t = np.asarray(wheel_t, float)
    good = np.isfinite(gt_yaw)
    if good.sum() < 3:
        return (wheel_t.copy(), np.full(len(wheel_t), '', dtype=str),
                np.full(len(wheel_t), '', dtype=str))
    tg = np.asarray(gt_t, float)[good]
    w_ref = smooth(tg, np.gradient(np.unwrap(np.asarray(gt_yaw)[good]), tg), tau)
    w_true = np.interp(wheel_t, tg, w_ref, left=np.nan, right=np.nan)
    w_meas = smooth(wheel_t, np.asarray(wheel_w, float), tau)
    return _label_runs(wheel_t, np.abs(w_meas - w_true), w_true, abs_thr, rel_thr,
                       min_duration, name, YAW_FAULT_TYPE)


def _label_runs(t, err, ref, abs_thr, rel_thr, min_duration, name, etype):
    bad = np.nan_to_num(err, nan=0.0) > np.maximum(abs_thr,
                                                   rel_thr * np.abs(np.nan_to_num(ref)))
    names = np.full(len(t), '', dtype=object)
    k = 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        if t[stop - 1] - t[start] >= min_duration:
            k += 1
            names[start:stop] = f'{name}_{k}'
    types = np.where(names != '', etype, '')
    return t.copy(), names.astype(str), types.astype(str)


def combine_labels(t, *streams):
    """Join label streams sampled on the same times ``t`` (LABEL_SEP-separated)."""
    names, types = [], []
    for i in range(len(t)):
        n = [str(st[0][i]) for st in streams if str(st[0][i])]
        k = [str(st[1][i]) for st in streams if str(st[0][i])]
        names.append(LABEL_SEP.join(n))
        types.append(LABEL_SEP.join(k))
    return np.asarray(t).copy(), np.array(names, dtype=str), np.array(types, dtype=str)


# ---------------------------------------------------------- pseudo commands
def pseudo_commands(source, wheel_t, wheel, gt_t=None, gt=None, tau=0.5):
    """Stand-in for the missing cmd_vel. Returns (cmd_t, cmd) or empty arrays.

    'none': no commands (the default; no model features can be built).
    'absent': placeholder zeros at the wheel timestamps, and the recording is marked
             ``has_commands=False``: features can be built, and only models that ignore
             the command inputs (task 'consistency_nocmd') may run on it. The honest
             choice for headline Rosario results.
    'wheel': causal low-pass of wheel odometry. Leaks the wheel sensor into the
             command inputs, so a wheel-odometry fault partly shows up in the
             "commands" too and consistency residuals shrink: a conservative,
             detection-weakening stand-in.
    'gt':    ground-truth forward speed and yaw rate (an oracle that leaks the
             reference; only for upper-bound analyses, never for headline results).
    """
    if source == 'none':
        return np.zeros(0), np.zeros((0, 2))
    if source == 'absent':
        return wheel_t.copy(), np.zeros((len(wheel_t), 2))
    if source == 'wheel':
        return wheel_t.copy(), np.column_stack(
            [smooth(wheel_t, wheel[:, k], tau, zero_phase=False) for k in range(2)])
    if source == 'gt':
        v = forward_speed(gt_t, gt)
        w = np.gradient(np.unwrap(gt[:, 2]), gt_t)
        good = np.isfinite(v)
        return gt_t[good], np.column_stack([v[good], w[good]])
    raise ValueError(f'unknown cmd source {source!r}')


# --------------------------------------------------------------- conversion
def convert(streams: RosarioStreams, cfg: ConversionConfig | None = None) -> Recording:
    """Turn raw Rosario streams into a Recording (pure function of its inputs)."""
    cfg = cfg or ConversionConfig()
    s, dedup = deduplicate(streams)
    quat = cfg.imu_rotation if cfg.imu_rotation is not None else s.imu_quat
    R, how = imu_to_base_rotation(s.accel, quat, s.imu_t, s.wheel_t, s.wheel[:, 0])
    gyro_b, accel_b = s.gyro @ R.T, s.accel @ R.T
    direction_info = {}
    if cfg.fix_direction:
        ok = np.asarray(s.fix_status) >= cfg.min_fix_status
        datum0 = np.asarray(s.fix)[ok][0]
        sign = travel_direction(s.fix_t, s.fix, s.fix_status, datum0, s.imu_t, gyro_b[:, 2],
                                s.wheel_t, cfg.min_fix_status, cfg.direction_window)
        moving = np.abs(s.wheel[:, 0]) > 0.05
        flipped = moving & (np.sign(s.wheel[:, 0]) != sign)
        wheel = s.wheel.copy()
        wheel[flipped] *= -1.0                       # v and the Ackermann w = v tan(d)/L
        direction_info = {'direction_flipped_fraction': float(flipped[moving].mean())
                          if moving.any() else 0.0,
                          'reversing_fraction': float((wheel[moving, 0] < 0).mean())
                          if moving.any() else 0.0}
        from dataclasses import replace
        s = replace(s, wheel=wheel)
    imu = planar_imu_series(s.imu_t, gyro_b, accel_b, s.wheel_t, s.wheel[:, 0],
                            cfg.gravity, cfg.gravity_tau)
    lever = cfg.lever_arm if cfg.lever_arm is not None else (
        s.lever_arm if s.lever_arm is not None else (0.0, 0.0))

    gt_t, gt, datum, info = rtk_ground_truth(
        s.fix_t, s.fix, s.fix_status, s.imu_t, imu[:, 0], s.wheel_t, s.wheel[:, 0],
        lever, cfg.min_fix_status, cfg.max_rtk_speed, cfg.heading_min_speed,
        cfg.heading_window)
    info.update(imu_rotation=how, lever_arm=[float(lever[0]), float(lever[1])], **dedup,
                **direction_info)
    if not np.isfinite(imu).all():
        raise ValueError(f'{s.name}: planar IMU has non-finite values')
    gps_t, gps, gps_cov, gps_status = degrade_gps(
        gt_t, gt[:, :2], datum, cfg.gps_rate, cfg.gps_std, cfg.gps_bias_std,
        cfg.gps_bias_tau, cfg.seed)

    label_t, labels, label_types = np.zeros(0), np.zeros(0, str), np.zeros(0, str)
    streams_ = []
    if cfg.slip_labels:
        v_true = forward_speed(gt_t, gt, s.wheel_t)
        _, n, k = natural_slip_labels(s.wheel_t, s.wheel[:, 0], v_true, cfg.slip_abs,
                                      cfg.slip_rel, cfg.slip_min_duration)
        streams_.append((n, k))
        info['slip_events'] = len(set(n) - {''})
    if cfg.yaw_labels:
        _, n, k = natural_yaw_labels(s.wheel_t, s.wheel[:, 1], gt_t, gt[:, 2], cfg.yaw_abs,
                                     cfg.yaw_rel, cfg.yaw_min_duration, cfg.yaw_smooth)
        streams_.append((n, k))
        info['yaw_fault_events'] = len(set(n) - {''})
    if streams_:
        label_t, labels, label_types = combine_labels(s.wheel_t, *streams_)
        info['labelled_fraction'] = float(np.mean(labels != ''))
    cmd_t, cmd = pseudo_commands(cfg.cmd_source, s.wheel_t, s.wheel, gt_t, gt, cfg.cmd_tau)
    info['cmd_source'] = cfg.cmd_source
    cfg.info = info
    return Recording(imu_t=s.imu_t, imu=imu, wheel_t=s.wheel_t, wheel=s.wheel,
                     gps_t=gps_t, gps=gps, gps_cov=gps_cov, gps_status=gps_status,
                     cmd_t=cmd_t, cmd=cmd, gt_t=gt_t, gt=gt, label_t=label_t,
                     labels=labels, label_types=label_types, gps_datum=datum,
                     has_commands=cfg.cmd_source not in ('none', 'absent'), name=s.name)


# --------------------------------------------------------------- bag reading
def save_streams(streams: RosarioStreams, path) -> None:
    """Raw non-image streams as a small .npz, so reconversion skips the bag."""
    arrays = {k: v for k, v in vars(streams).items() if v is not None}
    np.savez_compressed(path, **arrays)


def load_streams(path) -> RosarioStreams:
    data = np.load(path, allow_pickle=False)
    kw = {k: data[k] for k in data.files}
    kw['name'] = str(kw.get('name', ''))
    return RosarioStreams(**kw)


def _strip(frame: str) -> str:
    return frame.lstrip('/')


def read_bag(paths, preset: str = 'v1', topics: dict | None = None) -> RosarioStreams:
    """Read the non-image streams of one sequence from ROS1 (or ROS2) bag file(s) with
    the pure-Python ``rosbags`` package. Several paths are read as one (e.g. a v2 base
    bag plus its *_odom_fix.bag add-on). Image topics are never deserialized."""
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise ImportError(
            'reading Rosario bags needs the pure-Python "rosbags" package '
            '(pip install "rosbags>=0.9.20"); no ROS installation is required. '
            'The conversion functions in mamba_ekf.datasets.rosario work without it.'
        ) from exc
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    for p in paths:
        if re.search(r'\.bag\.\d+$', p.name):
            raise SystemExit(f'{p} is one part of a split download; join the parts first: '
                             f'cat {p.name[:-3]}.* > {p.name[:-3]}')
    top = dict(PRESETS[preset], **(topics or {}))
    roles = {top['imu']: 'imu', top['odom']: 'wheel', top['fix']: 'fix'}
    roles.update({t: 'tf' for t in top['tf']})

    cols = {k: [] for k in ('imu_t', 'gyro', 'accel', 'wheel_t', 'wheel', 'fix_t', 'fix',
                            'fix_status')}
    quat = lever = None
    with AnyReader(paths) as reader:
        conns = [c for c in reader.connections if c.topic in roles]
        found = {roles[c.topic] for c in conns}
        missing = {'imu', 'wheel', 'fix'} - found
        if missing:
            have = sorted({c.topic for c in reader.connections})
            raise SystemExit(f'{paths[0]}: no topic for {sorted(missing)} '
                             f'(looked for {top}); bag has {have}')
        for conn, t_ns, raw in reader.messages(connections=conns):
            role = roles[conn.topic]
            if role == 'tf' and quat is not None and lever is not None:
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            t = t_ns * 1e-9
            if role == 'imu':
                g, a = msg.angular_velocity, msg.linear_acceleration
                cols['imu_t'].append(t)
                cols['gyro'].append([g.x, g.y, g.z])
                cols['accel'].append([a.x, a.y, a.z])
            elif role == 'wheel':
                cols['wheel_t'].append(t)
                cols['wheel'].append([msg.twist.twist.linear.x, msg.twist.twist.angular.z])
            elif role == 'fix':
                cols['fix_t'].append(t)
                cols['fix'].append([msg.latitude, msg.longitude])
                cols['fix_status'].append(msg.status.status)
            else:
                for tf in msg.transforms:
                    child = _strip(tf.child_frame_id)
                    r, tr = tf.transform.rotation, tf.transform.translation
                    if top['imu_frame'] and child == top['imu_frame'] and quat is None:
                        quat = np.array([r.x, r.y, r.z, r.w])
                    if top['gps_frame'] and child == top['gps_frame'] and lever is None:
                        lever = np.array([tr.x, tr.y])
    arr = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
    order = {k: np.argsort(arr[k + '_t'], kind='stable') for k in ('imu', 'wheel', 'fix')}
    return RosarioStreams(
        imu_t=arr['imu_t'][order['imu']], gyro=arr['gyro'][order['imu']],
        accel=arr['accel'][order['imu']], wheel_t=arr['wheel_t'][order['wheel']],
        wheel=arr['wheel'][order['wheel']], fix_t=arr['fix_t'][order['fix']],
        fix=arr['fix'][order['fix']], fix_status=arr['fix_status'][order['fix']].astype(int),
        imu_quat=quat, lever_arm=lever, name=paths[0].name.split('.')[0])


# ----------------------------------------------------------------------- CLI
def _floats(text, n):
    vals = tuple(float(v) for v in text.split(','))
    if len(vals) != n:
        raise argparse.ArgumentTypeError(f'expected {n} comma-separated numbers')
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+',
                    help='one sequence: a .bag (v1), or a v2 base bag plus add-on bags')
    ap.add_argument('-o', '--out', default='data/rosario', help='output directory')
    ap.add_argument('--name', help='output name (default: first bag name)')
    ap.add_argument('--rate', type=float, default=20.0, help='feature rate [Hz]')
    ap.add_argument('--preset', choices=sorted(PRESETS), default='v1')
    ap.add_argument('--imu-topic'), ap.add_argument('--odom-topic')
    ap.add_argument('--fix-topic')
    ap.add_argument('--imu-rotation', type=lambda s: _floats(s, 4),
                    help='qx,qy,qz,qw base_link->imu (overrides tf)')
    ap.add_argument('--lever-arm', type=lambda s: _floats(s, 2),
                    help='x,y of the GPS antenna in base_link [m] (overrides tf)')
    ap.add_argument('--gravity', choices=('lowpass', 'none'), default='lowpass')
    ap.add_argument('--min-fix-status', type=int, default=STATUS_GBAS_FIX,
                    help='NavSatStatus below which RTK fixes are not ground truth')
    ap.add_argument('--gps-rate', type=float, default=1.0)
    ap.add_argument('--gps-std', type=float, default=1.5)
    ap.add_argument('--gps-bias-std', type=float, default=1.0)
    ap.add_argument('--gps-bias-tau', type=float, default=60.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-slip-labels', action='store_true')
    ap.add_argument('--slip-abs', type=float, default=0.15)
    ap.add_argument('--slip-rel', type=float, default=0.3)
    ap.add_argument('--slip-min-duration', type=float, default=1.0)
    ap.add_argument('--save-streams', metavar='DIR',
                    help='also save the raw non-image streams as DIR/<name>_streams.npz; '
                         'pass that file instead of bags to reconvert without the bag')
    ap.add_argument('--heading-window', type=float, default=30.0,
                    help='[s] smoothing of the RTK-track heading correction')
    ap.add_argument('--no-yaw-labels', action='store_true',
                    help='do not label odometry turn-rate faults')
    ap.add_argument('--keep-direction-flag', action='store_true',
                    help="trust the odometry's recorded direction (wrong in v1)")
    ap.add_argument('--cmd-source', choices=('none', 'absent', 'wheel', 'gt'),
                    default='absent',
                    help='stand-in for the missing cmd_vel (see pseudo_commands)')
    args = ap.parse_args(argv)

    topics = {k: v for k, v in (('imu', args.imu_topic), ('odom', args.odom_topic),
                                ('fix', args.fix_topic)) if v}
    if len(args.bags) == 1 and str(args.bags[0]).endswith('_streams.npz'):
        streams = load_streams(args.bags[0])
    else:
        streams = read_bag(args.bags, args.preset, topics)
        if args.save_streams:
            Path(args.save_streams).mkdir(parents=True, exist_ok=True)
            save_streams(streams, Path(args.save_streams) /
                         f'{args.name or streams.name}_streams.npz')
    if args.name:
        streams.name = args.name
    cfg = ConversionConfig(
        imu_rotation=args.imu_rotation, lever_arm=args.lever_arm, gravity=args.gravity,
        min_fix_status=args.min_fix_status, gps_rate=args.gps_rate, gps_std=args.gps_std,
        gps_bias_std=args.gps_bias_std, gps_bias_tau=args.gps_bias_tau, seed=args.seed,
        slip_labels=not args.no_slip_labels, slip_abs=args.slip_abs,
        slip_rel=args.slip_rel, slip_min_duration=args.slip_min_duration,
        cmd_source=args.cmd_source, heading_window=args.heading_window,
        fix_direction=not args.keep_direction_flag, yaw_labels=not args.no_yaw_labels)
    rec = convert(streams, cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f'{rec.name}.npz'
    if len(rec.cmd_t):
        rec.save(dest, rate_hz=args.rate)
    else:
        rec.save(dest)
        print(f'{rec.name}: no commands (--cmd-source none): saved raw streams only, '
              f'without model features')
    print(f'{rec.name}: {len(rec.imu_t)} imu, {len(rec.wheel_t)} wheel, {len(rec.gt_t)} gt, '
          f'{len(rec.gps_t)} gps, info {cfg.info} -> {dest}')


if __name__ == '__main__':
    main()
