"""Planar factor-graph localization with GTSAM (baseline for the paper).

Variables: a Pose2 keyframe every ``dt`` seconds and one constant gyro bias per run.
Factors:
  * odometry between consecutive keyframes, preintegrated from the gyro yaw rate
    (minus the bias variable) and the wheel forward speed, as the ESEKF's motion
    model does;
  * GNSS position factors on the keyframe nearest each fix;
  * priors on the first pose (position from the first fix, yaw as the ESEKF gets it)
    and on the bias.
GNSS and odometry factors use a Huber kernel, the usual robust choice in factor
graphs, so outliers are down-weighted rather than trusted.

Modes:
  batch   Levenberg-Marquardt over the whole run: a *smoother*, every estimate uses
          past and future measurements (an upper bound for any causal method).
  isam2   incremental smoothing; the estimate reported for each keyframe is the one
          available when it was added (causal, comparable to the filters).

Needs the ``gtsam`` Python package (pip install gtsam).
"""

import time
from functools import partial

import numpy as np

from mamba_ekf.esekf import NoiseParams
from mamba_ekf.evaluation.replay import ReplayResult
from mamba_ekf.geo import LocalENU
from mamba_ekf.recording import Recording


def _preintegrate(t_imu, gyro, t_wheel, v_wheel, t0, t1, bias):
    """Relative pose (dx, dy, dyaw) in the frame of the pose at t0."""
    i0, i1 = np.searchsorted(t_imu, [t0, t1])
    ts = np.concatenate([[t0], t_imu[i0:i1], [t1]])
    w = np.interp(ts[:-1], t_imu, gyro) - bias
    v = np.interp(ts[:-1], t_wheel, v_wheel) if len(t_wheel) else np.zeros(len(ts) - 1)
    dts = np.diff(ts)
    th = np.concatenate([[0.0], np.cumsum(w * dts)])[:-1]
    dx = float(np.sum(v * np.cos(th) * dts))
    dy = float(np.sum(v * np.sin(th) * dts))
    return dx, dy, float(np.sum(w * dts))


def factor_graph(rec: Recording, episode: dict, init_from_gt: bool, mode: str = 'isam2',
                 dt: float = 0.1, odo_xy_std: float = 0.02, odo_yaw_std: float = 0.005,
                 gps_std: float | None = None, huber: float = 1.345,
                 bias_std: float = 0.05) -> ReplayResult:
    """Run the factor graph on one recording; see the module docstring.

    ``odo_*_std`` are per-keyframe odometry sigmas [m, rad] (wheel speed noise and
    the planar model's error on rough terrain); ``gps_std`` defaults to the ESEKF's.
    """
    import gtsam
    from gtsam.symbol_shorthand import B, X

    start = time.perf_counter()
    noise = NoiseParams()
    gps_std = noise.gps_std if gps_std is None else gps_std
    t_imu, gyro = rec.imu_t, rec.imu[:, 0]
    t_w, v_w = rec.wheel_t, rec.wheel[:, 0] if len(rec.wheel_t) else np.zeros(0)

    # GNSS in a local ENU frame whose origin is the first fix (as the ESEKF does)
    enu = LocalENU()
    ok = rec.gps_status > -1 if len(rec.gps_status) == len(rec.gps_t) else \
        np.ones(len(rec.gps_t), dtype=bool)
    gps_t = rec.gps_t[ok]
    if not len(gps_t):
        raise ValueError(f'{rec.name}: no GNSS fixes')
    gps_xy = np.array([enu.to_local(*ll) for ll in rec.gps[ok]])
    origin = tuple(float(np.degrees(a)) for a in enu.origin)

    t0 = max(t_imu[0], gps_t[0])
    keys_t = np.arange(t0, t_imu[-1], dt)
    n = len(keys_t)
    fix_at = {}                                     # keyframe -> list of fixes
    for tg, xy in zip(gps_t, gps_xy):
        k = int(round((tg - t0) / dt))
        if 0 <= k < n and abs(keys_t[k] - tg) <= dt / 2:
            fix_at.setdefault(k, []).append(xy)

    yaw0 = float(np.interp(t0, rec.gt_t, np.unwrap(rec.gt[:, 2]))) \
        if init_from_gt and len(rec.gt_t) else 0.0
    yaw0_std = 0.05 if init_from_gt else np.pi

    robust = lambda base: gtsam.noiseModel.Robust.Create(              # noqa: E731
        gtsam.noiseModel.mEstimator.Huber.Create(huber), base)
    odo_noise = robust(gtsam.noiseModel.Diagonal.Sigmas(
        np.array([odo_xy_std, odo_xy_std, odo_yaw_std])))
    gps_noise = robust(gtsam.noiseModel.Isotropic.Sigma(2, gps_std))

    def odo_error(t_a, t_b, this, values, H):
        ka, kb, kbias = this.keys()
        pa, pb = values.atPose2(ka), values.atPose2(kb)
        bias = float(values.atVector(kbias)[0])

        def err(pa, pb, bias):
            meas = gtsam.Pose2(*_preintegrate(t_imu, gyro, t_w, v_w, t_a, t_b, bias))
            return gtsam.Pose2.Logmap(meas.between(pa.between(pb)))

        e = err(pa, pb, bias)
        if H is not None:
            eps = 1e-6
            for idx, (p, which) in enumerate(((pa, 0), (pb, 1))):
                J = np.zeros((3, 3))
                for d in range(3):
                    delta = np.zeros(3)
                    delta[d] = eps
                    q = p.retract(delta)
                    e2 = err(q, pb, bias) if which == 0 else err(pa, q, bias)
                    J[:, d] = (e2 - e) / eps
                H[idx] = J
            H[2] = ((err(pa, pb, bias + eps) - e) / eps).reshape(3, 1)
        return e

    def gps_error(z, this, values, H):
        p = values.atPose2(this.keys()[0])
        if H is not None:
            c, s = np.cos(p.theta()), np.sin(p.theta())
            H[0] = np.array([[c, -s, 0.0], [s, c, 0.0]])
        return np.array([p.x() - z[0], p.y() - z[1]])

    def factors_for(k, graph, init, prev_pose):
        """Add keyframe k's variable, odometry from k-1 and its GNSS factors."""
        if k == 0:
            z = fix_at.get(0, [gps_xy[0]])[0]
            pose = gtsam.Pose2(z[0], z[1], yaw0)
            graph.add(gtsam.PriorFactorPose2(X(0), pose, gtsam.noiseModel.Diagonal.Sigmas(
                np.array([gps_std, gps_std, yaw0_std]))))
            graph.add(gtsam.PriorFactorVector(B(0), np.zeros(1),
                                              gtsam.noiseModel.Isotropic.Sigma(1, bias_std)))
            init.insert(B(0), np.zeros(1))
        else:
            d = _preintegrate(t_imu, gyro, t_w, v_w, keys_t[k - 1], keys_t[k], 0.0)
            pose = prev_pose.compose(gtsam.Pose2(*d))
            graph.add(gtsam.CustomFactor(odo_noise, [X(k - 1), X(k), B(0)],
                                         partial(odo_error, keys_t[k - 1], keys_t[k])))
        for z in fix_at.get(k, []):
            graph.add(gtsam.CustomFactor(gps_noise, [X(k)], partial(gps_error, z)))
        init.insert(X(k), pose)
        return pose

    est = np.zeros((n, 3))
    cov = np.zeros((n, 3, 3))
    if mode == 'batch':
        graph, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
        pose = None
        for k in range(n):
            pose = factors_for(k, graph, init, pose)
        result = gtsam.LevenbergMarquardtOptimizer(graph, init).optimize()
        marg = gtsam.Marginals(graph, result)
        for k in range(n):
            p = result.atPose2(X(k))
            est[k] = (p.x(), p.y(), p.theta())
            cov[k] = marg.marginalCovariance(X(k))
    elif mode == 'isam2':
        isam = gtsam.ISAM2(gtsam.ISAM2Params())
        pose = None
        for k in range(n):
            graph, init = gtsam.NonlinearFactorGraph(), gtsam.Values()
            prev = isam.calculateEstimatePose2(X(k - 1)) if k else None
            pose = factors_for(k, graph, init, prev)
            isam.update(graph, init)
            p = isam.calculateEstimatePose2(X(k))
            est[k] = (p.x(), p.y(), p.theta())
            cov[k] = isam.marginalCovariance(X(k))
    else:
        raise ValueError(f'unknown factor-graph mode {mode!r}')

    # Pose2 covariance is in the body frame: rotate the position block to the world
    c, s = np.cos(est[:, 2]), np.sin(est[:, 2])
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    pos_cov = R @ cov[:, :2, :2] @ np.transpose(R, (0, 2, 1))
    v = np.interp(keys_t, t_w, v_w) if len(t_w) else np.full(n, np.nan)
    return ReplayResult(
        t=keys_t, state=np.column_stack([est, v]),
        std=np.sqrt(np.column_stack([pos_cov[:, 0, 0], pos_cov[:, 1, 1], cov[:, 2, 2]])),
        cov_xy=pos_cov[:, 0, 1], tick_t=np.zeros(0), scales=np.zeros((0, 3)),
        mismatch=np.zeros(0), latency=np.zeros(0),
        wall_time=time.perf_counter() - start, gps_rejected=0,
        first_gps_t=float(gps_t[0]), adaptive=False, enu_origin=origin)
