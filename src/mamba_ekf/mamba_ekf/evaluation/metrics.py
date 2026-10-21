"""Localization metrics from the project's evaluation plan.

Position RMSE, orientation error, recovery time after disturbances, detection
latency, false-alarm rate, inference latency and compute cost.
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from mamba_ekf.esekf import wrap_angle
from mamba_ekf.evaluation.replay import ReplayResult
from mamba_ekf.recording import Recording


@dataclass
class MetricParams:
    align: str = 'origin'         # origin: translate GT so the first GPS fix is (0, 0)
                                  # se2: least-squares rotation + translation
    post_window: float = 10.0     # s after a disturbance counted as its aftermath
    recovery_factor: float = 2.0  # recovered when error <= factor * reference RMSE ...
    recovery_floor: float = 0.5   # ... but never stricter than this [m]
    recovery_hold: float = 1.0    # error must stay below threshold this long [s]
    scale_eps: float = 1e-6       # scale > 1 + eps counts as "adapting"
    detection_hold: float = 0.5   # adapting must persist this long to count as detection


@dataclass
class EventMetrics:
    name: str
    start: float
    end: float
    rmse_during: float
    peak_error: float             # max error during the event and its aftermath
    recovery_time: float          # s after event end; nan if never recovered
    detection_latency: float      # s after event start until noise inflation is sustained
                                  # for detection_hold; nan if not detected / baseline


@dataclass
class RunMetrics:
    rmse_pos: float
    rmse_yaw_deg: float
    max_pos: float
    final_pos: float
    nominal_rmse_pos: float       # RMSE outside disturbances and their aftermath
    reference_rmse_pos: float     # RMSE before the first disturbance (recovery reference)
    recovery_threshold: float
    false_alarm_rate: float       # fraction of nominal ticks with inflated noise
    latency_mean_ms: float
    latency_p95_ms: float
    latency_max_ms: float
    realtime_factor: float        # compute time / recording duration
    gps_rejected: int
    events: list[EventMetrics] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class ErrorSeries:
    t: np.ndarray
    pos: np.ndarray               # position error [m]
    yaw: np.ndarray               # wrapped yaw error [rad]
    est_xy: np.ndarray            # aligned estimate (GT frame)
    gt_xy: np.ndarray


def _interp_pose(t_query, t, xy, yaw):
    x = np.interp(t_query, t, xy[:, 0])
    y = np.interp(t_query, t, xy[:, 1])
    th = wrap_angle(np.interp(t_query, t, np.unwrap(yaw)))
    return np.stack([x, y], axis=1), th


def _fit_se2(src, dst):
    """Rotation R and translation p minimising |R src + p - dst|^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    R = U @ np.diag([1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, mu_d - R @ mu_s


def error_series(rec: Recording, res: ReplayResult, align: str = 'origin') -> ErrorSeries:
    if not len(rec.gt_t):
        raise ValueError(f'{rec.name}: recording has no ground truth')
    lo, hi = max(rec.gt_t[0], res.t[0]), min(rec.gt_t[-1], res.t[-1])
    if np.isfinite(res.first_gps_t):
        lo = max(lo, res.first_gps_t)
    keep = (rec.gt_t >= lo) & (rec.gt_t <= hi)
    t, gt_xy, gt_yaw = rec.gt_t[keep], rec.gt[keep, :2], rec.gt[keep, 2]
    est_xy, est_yaw = _interp_pose(t, res.t, res.state[:, :2], res.state[:, 2])

    if align == 'origin':
        origin, _ = _interp_pose(np.array([res.first_gps_t]), rec.gt_t, rec.gt[:, :2],
                                 rec.gt[:, 2])
        est_xy = est_xy + origin[0]
    elif align == 'se2':
        R, p = _fit_se2(est_xy, gt_xy)
        est_xy = est_xy @ R.T + p
        est_yaw = wrap_angle(est_yaw + np.arctan2(R[1, 0], R[0, 0]))
    else:
        raise ValueError(f'unknown alignment {align!r}')

    return ErrorSeries(t=t, pos=np.linalg.norm(est_xy - gt_xy, axis=1),
                       yaw=wrap_angle(est_yaw - gt_yaw), est_xy=est_xy, gt_xy=gt_xy)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float('nan')


def first_sustained(t, flag, hold) -> int | None:
    """Index of the first sample where ``flag`` stays true for ``hold`` seconds."""
    if not len(t):
        return None
    bad = np.concatenate([[0], np.cumsum(~flag)])
    stop = np.searchsorted(t, t + hold, side='right')
    hits = np.flatnonzero(flag & (bad[stop] == bad[:-1]) & (t + hold <= t[-1]))
    return int(hits[0]) if len(hits) else None


def recovery_time(t, err, end, threshold, hold) -> float:
    """Time after ``end`` until the error drops below ``threshold`` for ``hold`` s."""
    after = t >= end
    i = first_sustained(t[after], err[after] <= threshold, hold)
    return float(t[after][i] - end) if i is not None else float('nan')


def compute_metrics(rec: Recording, res: ReplayResult,
                    params: MetricParams | None = None) -> RunMetrics:
    p = params or MetricParams()
    es = error_series(rec, res, p.align)
    intervals = rec.label_intervals()

    nominal = np.ones(len(es.t), dtype=bool)
    for _, start, end in intervals:
        nominal &= ~((es.t >= start) & (es.t < end + p.post_window))
    nominal_rmse = _rms(es.pos[nominal])
    # Recovery is judged against pre-disturbance accuracy: later "nominal" stretches
    # may already be degraded by an earlier event the filter never recovered from.
    reference = es.pos[es.t < intervals[0][1]] if intervals else es.pos
    reference_rmse = _rms(reference) if len(reference) else nominal_rmse
    threshold = max(p.recovery_factor * reference_rmse, p.recovery_floor) \
        if np.isfinite(reference_rmse) else p.recovery_floor

    adapting = ((res.scales > 1.0 + p.scale_eps).any(axis=1)
                if res.adaptive and len(res.tick_t) else None)
    events = []
    for name, start, end in intervals:
        during = (es.t >= start) & (es.t < end)
        aftermath = (es.t >= start) & (es.t < end + p.post_window)
        detection = float('nan')
        if adapting is not None:
            window = (res.tick_t >= start) & (res.tick_t < end)
            i = first_sustained(res.tick_t[window], adapting[window], p.detection_hold)
            if i is not None:
                detection = float(res.tick_t[window][i] - start)
        events.append(EventMetrics(
            name=name, start=float(start), end=float(end),
            rmse_during=_rms(es.pos[during]),
            peak_error=float(es.pos[aftermath].max()) if aftermath.any() else float('nan'),
            recovery_time=recovery_time(es.t, es.pos, end, threshold, p.recovery_hold),
            detection_latency=detection))

    false_alarm = float('nan')
    if adapting is not None:
        tick_nominal = ~rec.disturbed_mask(res.tick_t, margin=0.0)
        valid = tick_nominal & np.isfinite(res.mismatch)
        if valid.any():
            false_alarm = float(adapting[valid].mean())

    lat = res.latency[np.isfinite(res.latency)] * 1e3 if len(res.latency) else np.zeros(0)
    duration = res.t[-1] - res.t[0] if len(res.t) > 1 else float('nan')
    return RunMetrics(
        rmse_pos=_rms(es.pos), rmse_yaw_deg=float(np.degrees(_rms(es.yaw))),
        max_pos=float(es.pos.max()), final_pos=float(es.pos[-1]),
        nominal_rmse_pos=nominal_rmse, reference_rmse_pos=reference_rmse,
        recovery_threshold=float(threshold),
        false_alarm_rate=false_alarm,
        latency_mean_ms=float(lat.mean()) if len(lat) else float('nan'),
        latency_p95_ms=float(np.percentile(lat, 95)) if len(lat) else float('nan'),
        latency_max_ms=float(lat.max()) if len(lat) else float('nan'),
        realtime_factor=float(res.wall_time / duration),
        gps_rejected=res.gps_rejected, events=events)
