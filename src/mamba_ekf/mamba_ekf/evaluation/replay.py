"""Offline replay of a Recording through the localizer with an adaptation strategy.

Runs the exact Localizer code the ROS node uses, driven by recorded timestamps,
so every method sees identical inputs and results are reproducible. The
adaptation strategy (fixed, innovation-based, learned, oracle, ...) is an
``Adapter``; see mamba_ekf.experiments.adapters for the implementations.
"""

import time
from dataclasses import dataclass

import numpy as np

from mamba_ekf.esekf import PX, PY, V, YAW, NoiseParams, UpdateResult
from mamba_ekf.features import FEATURES
from mamba_ekf.localizer import Localizer, LocalizerParams
from mamba_ekf.recording import Recording

IMU, WHEEL, GPS, TICK = range(4)
DEFAULT_TICK_HZ = 20.0


class Adapter:
    """Adaptation strategy interface. The base class is the fixed-noise baseline.

    ``scales`` and ``R_override`` (full R matrices replacing a sensor's nominal
    covariance, or None) are read after every hook and applied to the filter.
    Ticks run on a fixed grid at ``rate_hz``; ``needs_features`` makes replay
    compute model features on that grid and pass them to ``prepare``.
    ``effective_scales`` is what gets logged for detection / false-alarm metrics.
    """
    needs_features = False
    feature_layout = FEATURES       # columns of the features passed to ``prepare``

    def __init__(self):
        self.rate_hz = DEFAULT_TICK_HZ
        self.scales = {'q_scale': 1.0, 'r_wheel_scale': 1.0, 'r_gps_scale': 1.0}
        self.R_override = {'wheel': None, 'gps': None}
        self.mismatch = float('nan')    # aggregate anomaly score at the last tick
        self.latency = float('nan')     # inference time of the last tick [s]
        # True while the adapter knows, from something other than the filter's own GPS
        # innovations, that GPS is faulty (see Localizer.gps_suspect).
        self.gps_suspect = False

    def prepare(self, rec: Recording, tick_t: np.ndarray, features: np.ndarray | None):
        """Called once before replay; reset all state here."""
        self.scales = dict.fromkeys(self.scales, 1.0)
        self.R_override = {'wheel': None, 'gps': None}
        self.mismatch = float('nan')
        self.latency = float('nan')
        self.gps_suspect = False

    def on_tick(self, i: int, t: float) -> None:
        pass

    def effective_scales(self) -> list[float]:
        """[q, r_wheel, r_gps] noise inflation relative to nominal, for logging."""
        return [self.scales['q_scale'], self.scales['r_wheel_scale'], self.scales['r_gps_scale']]

    def on_update(self, sensor: str, t: float, result: UpdateResult | None) -> None:
        pass


class MonitorAdapter(Adapter):
    """Runs a live MambaMonitor tick by tick (measures real per-tick latency)."""
    needs_features = True

    def __init__(self, monitor):
        super().__init__()
        if monitor.task.uses_gps:
            raise ValueError('GPS tasks need filter feedback: use LearnedAdapter')
        self.monitor = monitor
        self.rate_hz = monitor.rate_hz or DEFAULT_TICK_HZ

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        self.monitor.reset()
        self.features = features

    def on_tick(self, i, t):
        out = self.monitor.push(self.features[i])
        if out is not None:
            self.scales.update(out.scales)
            self.mismatch, self.latency = out.mismatch_score, out.latency_s


@dataclass
class ReplayResult:
    t: np.ndarray               # estimate times (one per IMU sample)
    state: np.ndarray           # (N, 4) x, y, yaw, v
    std: np.ndarray             # (N, 3) 1-sigma of x, y, yaw
    cov_xy: np.ndarray          # (N,) x-y position covariance (for position NEES)
    tick_t: np.ndarray          # adapter tick times
    scales: np.ndarray          # (M, 3) q, r_wheel, r_gps at each tick
    mismatch: np.ndarray        # (M,) adapter anomaly score
    latency: np.ndarray         # (M,) adapter inference time per tick [s]
    wall_time: float            # total replay compute time [s]
    gps_rejected: int
    first_gps_t: float          # ENU origin is the robot position at this time
    adaptive: bool              # False for the fixed-noise baseline
    enu_origin: tuple = (float('nan'), float('nan'))   # (lat, lon) [deg] of the ENU origin


def replay(rec: Recording, adapter=None, noise: NoiseParams | None = None,
           params: LocalizerParams | None = None, init_from_gt: bool = False) -> ReplayResult:
    """``adapter``: an Adapter, a MambaMonitor (wrapped live), or None (fixed noise)."""
    if adapter is None:
        adapter = Adapter()
    elif not isinstance(adapter, Adapter):
        adapter = MonitorAdapter(adapter)

    loc = Localizer(noise, params)
    if adapter.needs_features:
        tick_t, feats = rec.features(adapter.rate_hz, adapter.feature_layout)
    else:
        start = max(rec.imu_t[0], rec.wheel_t[0] if len(rec.wheel_t) else rec.imu_t[0])
        tick_t, feats = np.arange(start, rec.imu_t[-1], 1.0 / adapter.rate_hz), None
    adapter.prepare(rec, tick_t, feats)

    streams = [(rec.imu_t, IMU), (rec.wheel_t, WHEEL), (rec.gps_t, GPS), (tick_t, TICK)]
    times = np.concatenate([t for t, _ in streams])
    kinds = np.concatenate([np.full(len(t), k) for t, k in streams])
    index = np.concatenate([np.arange(len(t)) for t, _ in streams])
    order = np.lexsort((kinds, times))

    if init_from_gt and len(rec.gt_t):
        loc.ekf.x[YAW] = np.interp(rec.imu_t[0], rec.gt_t, np.unwrap(rec.gt[:, 2]))
        loc.ekf.P[YAW, YAW] = 0.05 ** 2

    has_cov = len(rec.gps_cov) == len(rec.gps_t)
    has_status = len(rec.gps_status) == len(rec.gps_t)
    # Plain Python scalars in the loop: indexing numpy arrays element by element costs
    # more than the filter arithmetic. Per-IMU outputs go into preallocated arrays.
    n_imu = len(rec.imu_t)
    states = np.empty((n_imu, 4))
    var = np.empty((n_imu, 3))
    covs = np.empty(n_imu)
    imu_rows = np.asarray(rec.imu, float).tolist()
    wheel_rows = np.asarray(rec.wheel, float).tolist() if len(rec.wheel_t) else []
    ekf = loc.ekf
    scales, mismatch, latency = [], [], []
    start = time.perf_counter()
    for kind, i, t in zip(kinds[order].tolist(), index[order].tolist(),
                          times[order].tolist()):
        if kind == IMU:
            gz, ax = imu_rows[i]
            loc.on_imu(t, gz, ax)
            x, P = ekf.x, ekf.P
            states[i] = x[:4]                   # PX, PY, YAW, V
            var[i] = (P[PX, PX], P[PY, PY], P[YAW, YAW])
            covs[i] = P[PX, PY]
            continue
        if kind == WHEEL:
            adapter.on_update('wheel', t, loc.on_wheel(*wheel_rows[i]))
        elif kind == GPS:
            cov = rec.gps_cov[i] if has_cov else None
            if cov is not None and np.isnan(cov).any():
                cov = None
            status = int(rec.gps_status[i]) if has_status else 0
            adapter.on_update('gps', t, loc.on_gps(*rec.gps[i], cov, status))
        else:
            adapter.on_tick(i, t)
            mismatch.append(adapter.mismatch)
            latency.append(adapter.latency)
        loc.set_scales(**adapter.scales)
        loc.ekf.R_override.update(adapter.R_override)
        loc.gps_suspect = adapter.gps_suspect
        if kind == TICK:
            scales.append(adapter.effective_scales())
    wall = time.perf_counter() - start

    return ReplayResult(
        t=np.asarray(rec.imu_t, float), state=states, std=np.sqrt(var), cov_xy=covs,
        tick_t=tick_t, scales=np.asarray(scales).reshape(-1, 3),
        mismatch=np.asarray(mismatch), latency=np.asarray(latency), wall_time=wall,
        gps_rejected=loc.gps_rejected,
        first_gps_t=float(rec.gps_t[0]) if len(rec.gps_t) else float('nan'),
        enu_origin=(tuple(float(np.degrees(a)) for a in loc.enu.origin)
                    if loc.enu.origin is not None else (float('nan'), float('nan'))),
        adaptive=type(adapter) is not Adapter)
