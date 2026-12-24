"""Generated-world metadata (mamba_ekf_sim's ``terrain_<seed>.json``).

The simulator places low-friction slip zones in the world: physical wheel-slip
disturbances, not injected ones. Their footprints are known, so a run's ground
truth tells when the robot was on one; these intervals become ``wheel_slip``
labels, exactly like the injector's, for evaluation.
"""

import json
from pathlib import Path

import numpy as np

from mamba_ekf.recording import LABEL_SEP, Recording

SLIP_TYPE = 'wheel_slip'


def load_world(path) -> dict:
    return json.loads(Path(path).read_text())


def world_datum(world: dict) -> np.ndarray:
    """GPS datum (lat, lon [deg]) of the world origin, i.e. of the ground-truth frame."""
    return np.array([float(world['latitude_deg']), float(world['longitude_deg'])])


def arena_half_size(world: dict) -> float:
    return 0.5 * float(world['size_m'])


def in_slip_zone(x, y, zone: dict, margin: float = 0.0):
    """Whether (x, y) lies on the zone's box (edge ``size`` x ``size/2``, rotated by yaw)."""
    dx, dy = np.asarray(x) - zone['x'], np.asarray(y) - zone['y']
    c, s = np.cos(zone['yaw']), np.sin(zone['yaw'])
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= zone['size'] / 2 + margin) & (np.abs(v) <= zone['size'] / 4 + margin)


def _fill_short_gaps(t, active, min_gap):
    """Treat exits shorter than ``min_gap`` seconds as still inside (edge flicker)."""
    active = active.copy()
    idx = np.flatnonzero(active)
    for a, b in zip(idx[:-1], idx[1:]):
        if b > a + 1 and t[b] - t[a] < min_gap:
            active[a:b] = True
    return active


def slip_zone_labels(gt_t, gt, zones: list[dict], margin: float = 0.0, min_gap: float = 1.0):
    """Label stream (times, '|'-joined names, types) marking slip-zone visits.

    Leaving a zone for less than ``min_gap`` seconds does not end the visit, so
    driving along an edge counts as one event. Only change points are kept (plus
    the last sample), which is all ``Recording.label_intervals`` needs.
    """
    gt_t, gt = np.asarray(gt_t), np.asarray(gt)
    if not len(gt_t) or not zones:
        return np.zeros(0), np.zeros(0, dtype=str), np.zeros(0, dtype=str)
    inside = np.stack([_fill_short_gaps(gt_t, in_slip_zone(gt[:, 0], gt[:, 1], z, margin),
                                        min_gap) for z in zones], axis=1)
    keep = np.ones(len(gt_t), dtype=bool)
    keep[1:-1] = (inside[1:-1] != inside[:-2]).any(axis=1)
    names = [LABEL_SEP.join(f'slip_zone_{j}' for j in np.flatnonzero(row)) for row in inside[keep]]
    types = [LABEL_SEP.join(SLIP_TYPE for _ in np.flatnonzero(row)) for row in inside[keep]]
    return gt_t[keep], np.array(names), np.array(types)


def merge_labels(rec: Recording, label_t, labels, types) -> Recording:
    """Union of the recording's label stream and another one, on the merged timeline."""
    streams = [(np.asarray(rec.label_t), rec.labels, rec.label_types),
               (np.asarray(label_t), labels, types)]
    streams = [s for s in streams if len(s[0])]
    if len(streams) < 2:
        t, names, kinds = streams[0] if streams else (np.zeros(0), labels, types)
    else:
        t = np.union1d(streams[0][0], streams[1][0])
        names, kinds = [], []
        for ti in t:
            row_names, row_types = [], []
            for st, sn, sk in streams:
                i = np.searchsorted(st, ti, side='right') - 1
                if i >= 0 and str(sn[i]):
                    row_names.append(str(sn[i]))
                    row_types.append(str(sk[i]) if len(sk) else '')
            names.append(LABEL_SEP.join(row_names))
            kinds.append(LABEL_SEP.join(row_types))
    rec.label_t, rec.labels, rec.label_types = np.asarray(t), np.array(names), np.array(kinds)
    return rec


def label_slip_zones(rec: Recording, world: dict, margin: float = 0.0,
                     min_gap: float = 1.0) -> int:
    """Add slip-zone labels to ``rec`` in place; returns the number of zones visited."""
    t, names, types = slip_zone_labels(rec.gt_t, rec.gt, world.get('slip_zones', []), margin,
                                       min_gap)
    if len(t):
        merge_labels(rec, t, names, types)
    return len({n for joined in names for n in str(joined).split(LABEL_SEP) if n})
