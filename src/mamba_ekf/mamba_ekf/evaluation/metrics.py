"""Localization metrics from the project's evaluation plan.

Position RMSE, orientation and speed error, recovery time after disturbances,
drift during GNSS outages, detection latency, false-alarm rate, filter
consistency (position NEES), threshold-free detection quality (AUROC and a
detection/false-alarm curve over anomaly-score thresholds), inference latency
and compute cost.
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from scipy.stats import rankdata

from mamba_ekf.esekf import wrap_angle
from mamba_ekf.geo import LocalENU
from mamba_ekf.evaluation.replay import ReplayResult
from mamba_ekf.recording import Recording


@dataclass
class MetricParams:
    align: str = 'origin'         # datum: estimate placed in the GT frame through the
                                  #   simulator's GPS datum (exact; needs rec.gps_datum)
                                  # origin: GT translated so the robot's true position at
                                  #   the first fix is (0, 0); the first fix's own noise
                                  #   then becomes a constant offset in every error
                                  # se2: least-squares rotation + translation (for
                                  #   estimators with their own frame, e.g. SLAM)
                                  # none: the estimate is already in the GT frame
    post_window: float = 10.0     # s after a disturbance counted as its aftermath
    recovery_factor: float = 2.0  # recovered when error <= factor * reference RMSE ...
    recovery_floor: float = 0.5   # ... but never stricter than this [m]
    recovery_hold: float = 1.0    # error must stay below threshold this long [s]
    scale_eps: float = 1e-6       # scale > 1 + eps counts as "adapting"
    detection_hold: float = 0.5   # adapting must persist this long to count as detection


CHI2_2_95 = 5.991                 # chi-square(2 dof) 95% quantile: NEES coverage bound
# Anomaly-score thresholds for the detection / false-alarm curve. Every adaptive
# method's score is normalised to ~1 under nominal conditions, so one grid fits all.
ROC_THRESHOLDS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0,
                  50.0, 100.0)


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
    rmse_speed: float             # forward speed error [m/s]
    mae_pos: float                # mean absolute position error [m]
    drift_pct: float              # final position error / distance travelled [%]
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
    nees_pos: float = float('nan')        # mean 2-dof position NEES (2 if consistent)
    nees_cov95: float = float('nan')      # fraction of time NEES <= chi2(2) 95% bound
    outage_drift_per_m: float = float('nan')  # error growth per metre during GNSS dropouts
    auroc: float = float('nan')           # anomaly score vs disturbance labels, per tick
    events: list[EventMetrics] = field(default_factory=list)
    roc: dict = field(default_factory=dict)   # {thresholds, false_alarm, detected, delay}

    def to_dict(self):
        return asdict(self)


@dataclass
class ErrorSeries:
    t: np.ndarray
    pos: np.ndarray               # position error [m]
    yaw: np.ndarray               # wrapped yaw error [rad]
    est_xy: np.ndarray            # aligned estimate (GT frame)
    gt_xy: np.ndarray
    cov_xy: np.ndarray | None = None   # (N, 2, 2) position covariance, aligned frame
    speed: np.ndarray | None = None    # forward speed error [m/s]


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
    cov = None
    if getattr(res, 'cov_xy', None) is not None and len(res.cov_xy) == len(res.t):
        sx = np.interp(t, res.t, res.std[:, 0])
        sy = np.interp(t, res.t, res.std[:, 1])
        cxy = np.interp(t, res.t, res.cov_xy)
        cov = np.stack([np.stack([sx ** 2, cxy], -1), np.stack([cxy, sy ** 2], -1)], -2)

    if align == 'datum':
        datum = np.asarray(rec.gps_datum, dtype=float)
        origin = np.asarray(res.enu_origin, dtype=float)
        if not (np.isfinite(datum).all() and np.isfinite(origin).all()):
            raise ValueError(f'{rec.name}: datum alignment needs rec.gps_datum and a GPS fix')
        enu = LocalENU()
        enu.set_origin(*datum)
        est_xy = est_xy + np.array(enu.to_local(*origin))
    elif align == 'origin':
        origin, _ = _interp_pose(np.array([res.first_gps_t]), rec.gt_t, rec.gt[:, :2],
                                 rec.gt[:, 2])
        est_xy = est_xy + origin[0]
    elif align == 'none':
        pass
    elif align == 'se2':
        R, p = _fit_se2(est_xy, gt_xy)
        est_xy = est_xy @ R.T + p
        est_yaw = wrap_angle(est_yaw + np.arctan2(R[1, 0], R[0, 0]))
        if cov is not None:
            cov = R @ cov @ R.T
    else:
        raise ValueError(f'unknown alignment {align!r}')

    speed = None
    if res.state.shape[1] > 3:
        speed = np.interp(t, res.t, res.state[:, 3]) - gt_forward_speed(rec, t)
    return ErrorSeries(t=t, pos=np.linalg.norm(est_xy - gt_xy, axis=1),
                       yaw=wrap_angle(est_yaw - gt_yaw), est_xy=est_xy, gt_xy=gt_xy,
                       cov_xy=cov, speed=speed)


def gt_forward_speed(rec: Recording, t_query, window: float = 0.5) -> np.ndarray:
    """Ground-truth body-frame forward speed by central differences over ``window``."""
    t, xy, yaw = rec.gt_t, rec.gt[:, :2], np.unwrap(rec.gt[:, 2])
    lo = np.searchsorted(t, t - window / 2)
    hi = np.minimum(np.searchsorted(t, t + window / 2, side='right') - 1, len(t) - 1)
    dt = np.where(t[hi] > t[lo], t[hi] - t[lo], np.nan)
    d = xy[hi] - xy[lo]
    v = (d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)) / dt
    ok = np.isfinite(v)
    return np.interp(t_query, t[ok], v[ok]) if ok.any() else np.full(len(t_query), np.nan)


def position_nees(es: ErrorSeries) -> np.ndarray:
    """e^T P^-1 e per sample for the 2-D position error (NaN where P is singular)."""
    if es.cov_xy is None:
        return np.full(len(es.t), np.nan)
    e = es.est_xy - es.gt_xy
    det = es.cov_xy[:, 0, 0] * es.cov_xy[:, 1, 1] - es.cov_xy[:, 0, 1] ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        q = (es.cov_xy[:, 1, 1] * e[:, 0] ** 2 - 2 * es.cov_xy[:, 0, 1] * e[:, 0] * e[:, 1]
             + es.cov_xy[:, 0, 0] * e[:, 1] ** 2) / det
    return np.where(det > 0, q, np.nan)


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U, ties averaged); NaN if undefined."""
    ok = np.isfinite(score)
    s, y = score[ok], positive[ok]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0 or np.ptp(s) == 0:
        return float('nan')
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def detection_curve(tick_t, score, nominal, intervals, hold,
                    thresholds=ROC_THRESHOLDS) -> dict:
    """False-alarm rate, detected fraction and mean delay at each score threshold."""
    fa, det, delay = [], [], []
    ok = np.isfinite(score)
    for tau in thresholds:
        alarm = ok & (score > tau)
        fa.append(float(alarm[nominal & ok].mean()) if (nominal & ok).any() else float('nan'))
        hits, lags = 0, []
        for _, start, end in intervals:
            w = (tick_t >= start) & (tick_t < end)
            i = first_sustained(tick_t[w], alarm[w], hold)
            if i is not None:
                hits += 1
                lags.append(float(tick_t[w][i] - start))
        det.append(hits / len(intervals) if intervals else float('nan'))
        delay.append(float(np.mean(lags)) if lags else float('nan'))
    return {'thresholds': list(thresholds), 'false_alarm': fa, 'detected': det,
            'delay': delay}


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
    roc_auc, roc = float('nan'), {}
    if adapting is not None:
        tick_nominal = ~rec.disturbed_mask(res.tick_t, margin=0.0)
        valid = tick_nominal & np.isfinite(res.mismatch)
        if valid.any():
            false_alarm = float(adapting[valid].mean())
        if np.isfinite(res.mismatch).any() and intervals:
            roc_auc = auroc(res.mismatch, ~tick_nominal)
            roc = detection_curve(res.tick_t, res.mismatch, tick_nominal, intervals,
                                  p.detection_hold)

    path = float(np.linalg.norm(np.diff(es.gt_xy, axis=0), axis=1).sum())
    nees = position_nees(es)
    finite_nees = nees[np.isfinite(nees)]

    types = rec.event_types()
    drifts = []
    for name, start, end in intervals:
        if types.get(name) != 'gps_dropout':
            continue
        w = (es.t >= start) & (es.t <= end)
        if w.sum() < 2:
            continue
        travelled = float(np.linalg.norm(np.diff(es.gt_xy[w], axis=0), axis=1).sum())
        if travelled > 1.0:
            drifts.append(float((es.pos[w][-1] - es.pos[w][0]) / travelled))

    lat = res.latency[np.isfinite(res.latency)] * 1e3 if len(res.latency) else np.zeros(0)
    duration = res.t[-1] - res.t[0] if len(res.t) > 1 else float('nan')
    return RunMetrics(
        rmse_pos=_rms(es.pos), rmse_yaw_deg=float(np.degrees(_rms(es.yaw))),
        rmse_speed=_rms(es.speed[np.isfinite(es.speed)]) if es.speed is not None
        else float('nan'),
        mae_pos=float(np.mean(es.pos)),
        drift_pct=float(100 * es.pos[-1] / path) if path > 1.0 else float('nan'),
        max_pos=float(es.pos.max()), final_pos=float(es.pos[-1]),
        nominal_rmse_pos=nominal_rmse, reference_rmse_pos=reference_rmse,
        recovery_threshold=float(threshold),
        false_alarm_rate=false_alarm,
        latency_mean_ms=float(lat.mean()) if len(lat) else float('nan'),
        latency_p95_ms=float(np.percentile(lat, 95)) if len(lat) else float('nan'),
        latency_max_ms=float(lat.max()) if len(lat) else float('nan'),
        realtime_factor=float(res.wall_time / duration),
        gps_rejected=res.gps_rejected,
        nees_pos=float(finite_nees.mean()) if len(finite_nees) else float('nan'),
        nees_cov95=float((finite_nees <= CHI2_2_95).mean()) if len(finite_nees)
        else float('nan'),
        outage_drift_per_m=float(np.mean(drifts)) if drifts else float('nan'),
        auroc=roc_auc, events=events, roc=roc)
