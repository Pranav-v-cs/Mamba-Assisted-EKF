"""Noise-adaptation strategies compared in the paper.

    FixedAdapter     no adaptation (classic ESEKF)
    NISAdapter       EWMA of the normalised innovation squared per sensor, mapped to
                     a noise scale with the same threshold/gain law as the Mamba
                     detector: a controlled baseline that differs from our method only
                     in the anomaly signal (filter innovation vs. learned prediction)
    IAEAdapter       innovation-based adaptive estimation (Mohamed & Schwarz, 1999):
                     full R from the windowed sample innovation covariance
    SageHusaAdapter  Sage-Husa adaptive filter (1969): recursive R estimate with a
                     forgetting factor
    LearnedAdapter   learned dynamics model + mismatch detector (Mamba = ours, or
                     GRU / LSTM / Transformer / TCN / MLP for the model comparison)
    OracleAdapter    inflates exactly the affected sensor while a labelled disturbance
                     is active: an upper bound needing ground-truth labels
    CombinedAdapter  element-wise max of several adapters' scales (hybrids)

Robust chi-square inflation is a Localizer option rather than an adapter.
"""

from collections import deque

import numpy as np

from mamba_ekf.disturbances import event_sensor
from mamba_ekf.evaluation.replay import Adapter
from mamba_ekf.features import FEATURES_GPS, GROUPS
from mamba_ekf.gps_check import GpsCheck, GpsCheckParams
from mamba_ekf.monitor_meta import MonitorParams

SENSOR_SCALE = {'wheel': 'r_wheel_scale', 'gps': 'r_gps_scale', 'imu': 'q_scale'}

FixedAdapter = Adapter


def threshold_law(score: float, threshold: float, gain: float, max_scale: float) -> float:
    """Shared score -> scale mapping (same as MismatchDetector)."""
    return float(np.clip(1.0 + gain * max(0.0, score - threshold), 1.0, max_scale))


class NISAdapter(Adapter):
    """Per-sensor EWMA of NIS / dof (expected 1 under a consistent filter)."""

    def __init__(self, sensors=('wheel', 'gps'), ewma_alpha=0.1, threshold=2.0, gain=1.0,
                 max_scale=100.0):
        super().__init__()
        self.sensors = tuple(sensors)
        self.alpha, self.threshold, self.gain, self.max_scale = (
            ewma_alpha, threshold, gain, max_scale)

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        self.score = dict.fromkeys(self.sensors, 1.0)

    def on_update(self, sensor, t, result):
        if sensor not in self.sensors or result is None:
            return
        nis_per_dof = result.nis / len(result.innovation)
        self.score[sensor] = (1 - self.alpha) * self.score[sensor] + self.alpha * nis_per_dof
        self.scales[SENSOR_SCALE[sensor]] = threshold_law(
            self.score[sensor], self.threshold, self.gain, self.max_scale)

    def on_tick(self, i, t):
        self.mismatch = max(self.score.values())


class _CovarianceEstimator(Adapter):
    """Base for adapters that estimate each sensor's full R from its innovations.

    The estimate replaces the nominal R (``R_override``). Raw estimates of the form
    C - H P H^T can lose positive definiteness, so they are symmetrised and their
    eigenvalues clipped to [min_scale * lambda_min, max_scale * lambda_max] of the
    nominal R, the usual practical safeguard.
    """

    def __init__(self, sensors=('wheel', 'gps'), min_scale=0.1, max_scale=100.0):
        super().__init__()
        self.sensors = tuple(sensors)
        self.min_scale, self.max_scale = min_scale, max_scale

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        self.ratio = dict.fromkeys(self.sensors, 1.0)

    def safeguard(self, R_hat, R_nominal):
        R_hat = 0.5 * (R_hat + R_hat.T)
        lo, hi = np.linalg.eigvalsh(R_nominal)[[0, -1]]
        w, V = np.linalg.eigh(R_hat)
        w = np.clip(w, self.min_scale * lo, self.max_scale * hi)
        return (V * w) @ V.T

    def set_estimate(self, sensor, R_hat, R_nominal):
        self.R_override[sensor] = R_hat
        self.ratio[sensor] = float(np.trace(R_hat) / np.trace(R_nominal))

    def effective_scales(self):
        return [1.0, self.ratio.get('wheel', 1.0), self.ratio.get('gps', 1.0)]

    def on_tick(self, i, t):
        self.mismatch = max(self.ratio.values())


class IAEAdapter(_CovarianceEstimator):
    """Innovation-based adaptive estimation (Mohamed & Schwarz, J. Geodesy 1999).

    R_k = C_k - H P_k^- H^T with C_k the sample innovation covariance over the
    last ``window`` updates of that sensor.
    """

    def __init__(self, sensors=('wheel', 'gps'), window=20, min_scale=0.1, max_scale=100.0):
        super().__init__(sensors, min_scale, max_scale)
        self.window = window

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        self.history = {s: deque(maxlen=self.window) for s in self.sensors}

    def on_update(self, sensor, t, result):
        if sensor not in self.sensors or result is None:
            return
        hist = self.history[sensor]
        hist.append(np.outer(result.innovation, result.innovation))
        if len(hist) < hist.maxlen:
            return
        HPH = result.S - result.R                    # prior covariance projected
        R_hat = self.safeguard(np.mean(hist, axis=0) - HPH, result.R_nominal)
        self.set_estimate(sensor, R_hat, result.R_nominal)


class SageHusaAdapter(_CovarianceEstimator):
    """Sage-Husa adaptive filter (Sage & Husa, 1969) for the measurement noise.

    R_k = (1 - d_k) R_{k-1} + d_k (v_k v_k^T - H P_k^- H^T), with
    d_k = (1 - b) / (1 - b^(k+1)) and forgetting factor ``b``. The stored estimate
    is safeguarded at every step.
    """

    def __init__(self, sensors=('wheel', 'gps'), b=0.97, min_scale=0.1, max_scale=100.0):
        super().__init__(sensors, min_scale, max_scale)
        self.b = b

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        self.k = dict.fromkeys(self.sensors, 0)
        self.R_est = dict.fromkeys(self.sensors)

    def on_update(self, sensor, t, result):
        if sensor not in self.sensors or result is None:
            return
        k = self.k[sensor]
        d = (1.0 - self.b) / (1.0 - self.b ** (k + 1))
        prev = self.R_est[sensor] if self.R_est[sensor] is not None else result.R_nominal
        HPH = result.S - result.R
        raw = (1.0 - d) * prev + d * (np.outer(result.innovation, result.innovation) - HPH)
        self.R_est[sensor] = self.safeguard(raw, result.R_nominal)
        self.k[sensor] = k + 1
        self.set_estimate(sensor, self.R_est[sensor], result.R_nominal)


class LearnedAdapter(Adapter):
    """Learned dynamics model + mismatch detector with precomputed predictions.

    ``groups`` restricts which noise scales are adapted (ablation), e.g.
    ``['r_wheel_scale']``. Predictions come from ``MambaMonitor.predict_sequence``,
    which matches tick-by-tick inference (see tests); latency is measured separately.
    If ``cache_file`` is set and exists, predictions are loaded from it instead
    (the experiment runner precomputes them on the GPU).

    A model of a GPS task also predicts how far GPS should say the robot moved; a
    GpsCheck (settings ``gps``) turns that into GPS noise, extra wheel noise and
    ``gps_suspect``.
    """
    needs_features = True

    def __init__(self, model_path: str | None, params: MonitorParams | None = None,
                 groups: list[str] | None = None, device: str = 'cpu', monitor=None,
                 gps: dict | None = None):
        """``monitor``: a ready monitor instead of loading ``model_path`` (e.g. a
        torch-free monitor_meta.CachedMonitor when predictions are cached)."""
        super().__init__()
        unknown = set(groups or []) - set(GROUPS) - {'r_gps_scale'}
        if unknown:
            raise ValueError(f'unknown adaptation groups {sorted(unknown)}')
        if monitor is None:
            from mamba_ekf.monitor import MambaMonitor     # torch: only when needed
            monitor = MambaMonitor(model_path, params, device=device)
        self.monitor = monitor
        if groups is not None:          # the model's task decides which channels feed each
            self.monitor.groups = {g: idx for g, idx in self.monitor.groups.items()
                                   if g in groups}
        self.rate_hz = self.monitor.rate_hz or self.rate_hz
        self.cache_file = None
        self.feature_layout = tuple(self.monitor.features)
        self.gps_params = None
        if self.feature_layout == FEATURES_GPS:
            self.gps_params = GpsCheckParams(**(gps or {}))
            self.gps_channels = [list(self.monitor.targets).index(c)
                                 for c in ('gps_step', 'gps_track')]
        elif gps:
            raise ValueError("'gps' settings need a model trained on a GPS task")
        # GPS channels feed GPS and wheel noise; ``groups`` restricts those too
        self.adapts = {g: groups is None or g in groups
                       for g in ('r_wheel_scale', 'r_gps_scale')}

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        self.monitor.check_recording(rec)
        features = features[:, :len(self.feature_layout)]
        self.predicted = None
        if self.cache_file is not None and self.cache_file.exists():
            cached = np.load(self.cache_file)
            if cached.shape == (len(features), len(self.monitor.targets)):
                self.predicted = cached
        if self.predicted is None:
            self.predicted = self.monitor.predict_sequence(features)
        self.observed = features[:, self.monitor.target_idx_np]
        self.detector = self.monitor.make_detector()
        if self.gps_params is not None:
            self.check = GpsCheck(self.gps_params)
            self.new_fix = None

    def on_tick(self, i, t):
        if np.isnan(self.predicted[i, 0]):
            return
        self.scales.update(self.detector.update(self.predicted[i], self.observed[i]))
        self.mismatch = max(self.detector.group_scores().values(), default=0.0)
        if self.gps_params is not None:
            self._check_gps(i)

    def on_update(self, sensor, t, result):
        if sensor == 'gps' and self.gps_params is not None and result is not None:
            self.new_fix = (t, result.nis)

    def _check_gps(self, i):
        if self.new_fix is not None:
            (t, nis), self.new_fix = self.new_fix, None
            z = [(self.observed[i, c] - self.predicted[i, c]) / self.monitor.residual_std[c]
                 for c in self.gps_channels]
            self.check.on_fix(t, float(z[0]), float(z[1]), nis)
        if self.adapts['r_wheel_scale']:
            self.scales['r_wheel_scale'] = max(self.scales['r_wheel_scale'],
                                               self.check.wheel_scale)
        if self.adapts['r_gps_scale']:
            self.scales['r_gps_scale'] = self.check.gps_scale
            self.gps_suspect = self.check.suspect
        self.mismatch = max(self.mismatch, self.check.score)


class OracleAdapter(Adapter):
    """Inflates the noise of the sensor a labelled disturbance affects."""

    def __init__(self, scale=100.0, sensors=('wheel', 'gps', 'imu')):
        super().__init__()
        self.scale, self.sensors = scale, tuple(sensors)

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        types = rec.event_types()
        self.intervals = []
        for name, start, end in rec.label_intervals():
            etype = types.get(name, name)        # untyped labels: name is usually the type
            sensor = event_sensor(etype)
            if sensor is None:
                raise ValueError(f'{rec.name}: cannot tell which sensor {name!r} affects')
            if sensor in self.sensors:
                self.intervals.append((SENSOR_SCALE[sensor], start, end))
        self.mismatch = 0.0

    def on_tick(self, i, t):
        for key in self.scales:
            self.scales[key] = 1.0
        for key, start, end in self.intervals:
            if start <= t < end:
                self.scales[key] = self.scale
        self.gps_suspect = any(key == 'r_gps_scale' and start <= t < end
                               for key, start, end in self.intervals)


class CombinedAdapter(Adapter):

    def __init__(self, adapters: list[Adapter]):
        super().__init__()
        self.adapters = adapters
        self.needs_features = any(a.needs_features for a in adapters)
        rates = {a.rate_hz for a in adapters if a.needs_features}
        if len(rates) > 1:
            raise ValueError(f'combined learned adapters need one rate, got {rates}')
        self.rate_hz = rates.pop() if rates else self.rate_hz
        self.feature_layout = max((a.feature_layout for a in adapters), key=len)

    def prepare(self, rec, tick_t, features):
        super().prepare(rec, tick_t, features)
        for a in self.adapters:
            a.prepare(rec, tick_t, features)

    def _merge(self):
        for key in self.scales:
            self.scales[key] = max(a.scales[key] for a in self.adapters)
        for sensor in self.R_override:
            estimates = [a.R_override[sensor] for a in self.adapters
                         if a.R_override[sensor] is not None]
            self.R_override[sensor] = (max(estimates, key=np.trace) if estimates else None)
        self.gps_suspect = any(a.gps_suspect for a in self.adapters)
        scores = [a.mismatch for a in self.adapters if np.isfinite(a.mismatch)]
        self.mismatch = max(scores) if scores else float('nan')

    def effective_scales(self):
        return list(np.max([a.effective_scales() for a in self.adapters], axis=0))

    def on_tick(self, i, t):
        for a in self.adapters:
            a.on_tick(i, t)
        self._merge()

    def on_update(self, sensor, t, result):
        for a in self.adapters:
            a.on_update(sensor, t, result)
        self._merge()
