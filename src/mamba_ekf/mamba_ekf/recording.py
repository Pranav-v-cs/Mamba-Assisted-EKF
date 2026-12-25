"""A recorded run: raw sensor streams, ground truth and disturbance labels.

Saved as a single .npz by bag_to_npz and consumed by training (``features``)
and offline evaluation (raw streams, ``gt``, labels). Times are in seconds.
"""

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from mamba_ekf.features import (FEATURES, FEATURES_GPS, GPS_FEATURES, GPS_MAX_AGE,
                                gps_distances, zoh_resample)
from mamba_ekf.geo import LocalENU

LABEL_SEP = '|'


def _empty(cols):
    return field(default_factory=lambda: np.zeros((0, cols)) if cols else np.zeros(0))


@dataclass
class Recording:
    imu_t: np.ndarray = _empty(0)
    imu: np.ndarray = _empty(2)          # gyro_z, accel_x
    wheel_t: np.ndarray = _empty(0)
    wheel: np.ndarray = _empty(2)        # v, w
    gps_t: np.ndarray = _empty(0)
    gps: np.ndarray = _empty(2)          # lat, lon [deg]
    gps_cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 2)))  # NaN = unknown
    gps_status: np.ndarray = _empty(0)
    cmd_t: np.ndarray = _empty(0)
    cmd: np.ndarray = _empty(2)          # v, w
    gt_t: np.ndarray = _empty(0)
    gt: np.ndarray = _empty(3)           # x, y, yaw in the ground-truth frame
    label_t: np.ndarray = _empty(0)
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=str))  # '|'-joined
    label_types: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=str))  # parallel
    # Simulator GPS datum (lat, lon [deg]) of the ground-truth frame's origin; NaN if
    # unknown. Lets evaluation place the estimate in the ground-truth frame exactly.
    gps_datum: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    # False when the robot's commands were not logged: ``cmd`` then holds placeholder
    # zeros so features can be built, and only models that ignore the command inputs
    # may be run on it (MambaMonitor.check_recording enforces this).
    has_commands: bool = True
    name: str = ''

    # ----------------------------------------------------------------- features
    def features(self, rate_hz: float, layout: tuple[str, ...] = FEATURES
                 ) -> tuple[np.ndarray, np.ndarray]:
        """Model features on a fixed-rate grid, columns as in ``layout``
        (features.FEATURES or FEATURES_GPS; the grid is the same for both)."""
        series = {
            'cmd_v': (self.cmd_t, self.cmd[:, 0]), 'cmd_w': (self.cmd_t, self.cmd[:, 1]),
            'imu_ax': (self.imu_t, self.imu[:, 1]), 'imu_wz': (self.imu_t, self.imu[:, 0]),
            'wheel_v': (self.wheel_t, self.wheel[:, 0]),
            'wheel_w': (self.wheel_t, self.wheel[:, 1]),
        }
        grid, feats = zoh_resample(series, rate_hz)
        if tuple(layout) == FEATURES:
            return grid, feats
        if tuple(layout) != FEATURES_GPS:
            raise ValueError(f'unknown feature layout {layout}')
        return grid, np.column_stack([feats, self._gps_features(grid)]).astype(np.float32)

    def _gps_features(self, grid: np.ndarray) -> np.ndarray:
        ok = np.isfinite(self.gps).all(axis=1)
        if len(self.gps_status) == len(self.gps_t):
            ok &= self.gps_status > -1                      # NavSatStatus.STATUS_NO_FIX
        t = self.gps_t[ok]
        out = np.full((len(grid), len(GPS_FEATURES)), np.nan)
        if len(t) == 0:
            return out
        enu = LocalENU()
        dist = gps_distances(t, np.array([enu.to_local(*fix) for fix in self.gps[ok]]))
        i = np.searchsorted(t, grid, side='right') - 1
        fresh = (i >= 0) & (grid - t[np.maximum(i, 0)] <= GPS_MAX_AGE)
        out[fresh] = dist[i[fresh]]
        return out

    # ------------------------------------------------------------------- labels
    def label_intervals(self) -> list[tuple[str, float, float]]:
        """Contiguous (name, start, end) intervals of each labelled disturbance."""
        intervals, open_since = [], {}
        for t, joined in zip(self.label_t, self.labels):
            active = set(filter(None, str(joined).split(LABEL_SEP)))
            for name in active - open_since.keys():
                open_since[name] = t
            for name in set(open_since) - active:
                intervals.append((name, open_since.pop(name), t))
        end = self.label_t[-1] if len(self.label_t) else 0.0
        intervals += [(name, start, end) for name, start in open_since.items()]
        return sorted(intervals, key=lambda i: i[1])

    def event_types(self) -> dict[str, str]:
        """Disturbance name -> type (empty if the recording predates typed labels)."""
        types = {}
        for names, kinds in zip(self.labels, self.label_types):
            for name, kind in zip(str(names).split(LABEL_SEP), str(kinds).split(LABEL_SEP)):
                if name:
                    types[name] = kind
        return types

    def disturbed_mask(self, times: np.ndarray, margin: float = 0.0) -> np.ndarray:
        mask = np.zeros(len(times), dtype=bool)
        for _, start, end in self.label_intervals():
            mask |= (times >= start - margin) & (times < end + margin)
        return mask

    # ---------------------------------------------------------------------- I/O
    def save(self, path, rate_hz: float | None = None) -> None:
        arrays = {f.name: getattr(self, f.name) for f in fields(self)}
        if rate_hz is not None:
            times, feats = self.features(rate_hz)
            arrays.update(times=times, features=feats, feature_names=np.array(FEATURES),
                          rate_hz=rate_hz)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path) -> 'Recording':
        data = np.load(path, allow_pickle=False)
        kwargs = {f.name: data[f.name] for f in fields(cls) if f.name in data}
        kwargs['name'] = str(kwargs.get('name', '')) or Path(path).stem
        if 'has_commands' in kwargs:
            kwargs['has_commands'] = bool(kwargs['has_commands'])
        return cls(**kwargs)
