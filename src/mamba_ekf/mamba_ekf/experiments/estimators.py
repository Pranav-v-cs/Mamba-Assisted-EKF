"""Non-ESEKF estimators compared on the same episodes and metrics.

An ``estimator`` method produces a trajectory for an episode without going
through the ESEKF replay: an external system (visual or LiDAR SLAM, run on the
recorded bags) whose output is read from a file, or an offline estimator such as
the factor-graph smoother. Each returns a ``ReplayResult`` with no adaptation
data, so detection and false-alarm metrics are NaN for it.

    methods:
      orbslam: {type: estimator, estimator: trajectory_file, label: Visual SLAM,
                params: {path: ../results/slam/vslam/{recording}_{scenario}.csv},
                metrics: {align: se2}}

Register new estimators in ``ESTIMATORS``: ``fn(rec, episode, init_from_gt,
**params) -> ReplayResult``. Raise ``EpisodeSkipped`` when an estimator has no
result for an episode (e.g. SLAM was only run on clean recordings); such runs are
neither stored nor counted as errors.
"""

import copy
import zlib
from pathlib import Path

import numpy as np

from mamba_ekf.evaluation.replay import ReplayResult, replay
from mamba_ekf.geo import EARTH_RADIUS
from mamba_ekf.recording import Recording

TRAJECTORY_COLUMNS = ('t', 'x', 'y', 'yaw')              # required, in this order
OPTIONAL_COLUMNS = ('v', 'std_x', 'std_y', 'cov_xy')     # by header name


class EpisodeSkipped(Exception):
    """The estimator has no result for this episode."""


def result_from_trajectory(rec: Recording, t, x, y, yaw, v=None, std_x=None, std_y=None,
                           cov_xy=None, wall_time: float = 0.0) -> ReplayResult:
    """Wrap a trajectory (already in its own or the ground-truth frame) as a result."""
    n = len(t)
    nan = np.full(n, np.nan)

    def col(a):
        return nan if a is None else np.asarray(a, dtype=float)

    std = np.stack([col(std_x), col(std_y), nan], axis=1)
    return ReplayResult(
        t=np.asarray(t, dtype=float),
        state=np.stack([col(x), col(y), col(yaw), col(v)], axis=1),
        std=std, cov_xy=col(cov_xy) if cov_xy is not None else nan,
        tick_t=np.zeros(0), scales=np.zeros((0, 3)), mismatch=np.zeros(0),
        latency=np.zeros(0), wall_time=wall_time, gps_rejected=0,
        first_gps_t=float(rec.gps_t[0]) if len(rec.gps_t) else float('nan'),
        adaptive=False)


def read_trajectory(path) -> dict[str, np.ndarray]:
    """CSV with a header: t, x, y, yaw [rad], then any of v, std_x, std_y, cov_xy."""
    data = np.genfromtxt(path, delimiter=',', names=True, dtype=float)
    names = data.dtype.names or ()
    missing = [c for c in TRAJECTORY_COLUMNS if c not in names]
    if missing:
        raise ValueError(f'{path}: missing columns {missing} (have {list(names)})')
    data = np.atleast_1d(data)
    order = np.argsort(data['t'])
    return {c: data[c][order] for c in TRAJECTORY_COLUMNS + OPTIONAL_COLUMNS if c in names}


def trajectory_file(rec: Recording, episode: dict, init_from_gt: bool, path: str,
                    root: str = '.') -> ReplayResult:
    """Trajectory from a CSV; ``path`` may use {recording}, {scenario} and {seed}.

    Times must be on the recording's clock (seconds, as in the .npz). Relative
    paths resolve against ``root`` (the experiment file's directory).
    """
    seed = episode.get('injection_seed')
    p = Path(path.format(recording=episode['recording'], scenario=episode['scenario'],
                         seed='-' if seed is None else seed))
    if not p.is_absolute():
        p = Path(root) / p
    if not p.exists():
        raise EpisodeSkipped(f'no trajectory {p}')
    return result_from_trajectory(rec, **read_trajectory(p))


GPS_MULTIPATH_EVENTS = ('gps_noise', 'gps_bias')


def rtk_fixes(rec: Recording, seed: int = 0, fix_std: float = 0.02, float_std: float = 0.3,
              mean_fix_s: float = 120.0, mean_float_s: float = 15.0):
    """Simulated RTK-GNSS positions at the recording's GPS times.

    Positions are ground truth plus white noise whose level follows a two-state
    Markov chain (fix <-> float, exponential dwell times with the given means); while
    a labelled multipath event (gps_noise, gps_bias) is active the receiver is held in
    float. GPS times missing from the recording (dropouts, outages) stay missing.
    Returns (lat, lon [deg], std [m], is_fix) per GPS time; needs rec.gps_datum.
    """
    datum = np.asarray(rec.gps_datum, dtype=float)
    if not np.isfinite(datum).all():
        raise ValueError(f'{rec.name}: simulated RTK needs rec.gps_datum')
    rng = np.random.default_rng(seed)
    t = rec.gps_t
    x = np.interp(t, rec.gt_t, rec.gt[:, 0])
    y = np.interp(t, rec.gt_t, rec.gt[:, 1])
    multipath = np.zeros(len(t), dtype=bool)
    types = rec.event_types()
    for name, start, end in rec.label_intervals():
        if types.get(name) in GPS_MULTIPATH_EVENTS:
            multipath |= (t >= start) & (t < end)
    is_fix = np.zeros(len(t), dtype=bool)
    state, last = True, t[0] if len(t) else 0.0
    for i, ti in enumerate(t):
        dt = max(0.0, ti - last)
        last = ti
        if rng.random() < 1.0 - np.exp(-dt / (mean_fix_s if state else mean_float_s)):
            state = not state
        is_fix[i] = state and not multipath[i]
    std = np.where(is_fix, fix_std, float_std)
    east = x + rng.normal(0.0, 1.0, len(t)) * std
    north = y + rng.normal(0.0, 1.0, len(t)) * std
    lat0, lon0 = np.radians(datum)
    lat = np.degrees(lat0 + north / EARTH_RADIUS)
    lon = np.degrees(lon0 + east / (EARTH_RADIUS * np.cos(lat0)))
    return lat, lon, std, is_fix


def rtk_esekf(rec: Recording, episode: dict, init_from_gt: bool, **rtk) -> ReplayResult:
    """The fixed-noise ESEKF with its GNSS replaced by simulated RTK (see rtk_fixes).

    The fix/float standard deviation is passed as the measurement covariance, as an
    RTK receiver reports it. Seeded per recording and injection seed (reproducible).
    """
    seed = zlib.crc32(f"{episode['recording']}|{episode.get('injection_seed')}".encode())
    lat, lon, std, _ = rtk_fixes(rec, seed=seed, **rtk)
    r = copy.copy(rec)
    r.gps = np.stack([lat, lon], axis=1)
    r.gps_cov = np.einsum('i,jk->ijk', std ** 2, np.eye(2))
    r.gps_status = np.zeros(len(rec.gps_t), dtype=int)
    return replay(r, None, init_from_gt=init_from_gt)


def factor_graph(rec, episode, init_from_gt, **params):
    from mamba_ekf.experiments.factor_graph import factor_graph as fg   # needs gtsam
    return fg(rec, episode, init_from_gt, **params)


ESTIMATORS = {
    'trajectory_file': trajectory_file,
    'rtk_esekf': rtk_esekf,
    'factor_graph': factor_graph,
}


def run_estimator(spec: dict, rec: Recording, episode: dict, init_from_gt: bool,
                  root: str = '.') -> ReplayResult:
    name = spec['estimator']
    if name not in ESTIMATORS:
        raise ValueError(f'unknown estimator {name!r}; registered: {sorted(ESTIMATORS)}')
    params = dict(spec.get('params') or {})
    if name == 'trajectory_file':
        params.setdefault('root', root)
    return ESTIMATORS[name](rec, episode, init_from_gt, **params)
