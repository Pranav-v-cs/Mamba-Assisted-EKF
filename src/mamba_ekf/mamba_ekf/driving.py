"""Seeded random driving for data collection.

The robot follows piecewise-constant velocity targets drawn at random intervals
(including occasional stops and turns in place, so the dynamics model sees the full
operating range), approached with acceleration limits like a real base controller.
Near the edge of the terrain it turns back towards the centre.
"""

from dataclasses import dataclass, replace

import numpy as np

from mamba_ekf.esekf import wrap_angle


@dataclass
class DriveParams:
    v_min: float = 0.2              # m/s, when moving
    v_max: float = 1.5
    w_max: float = 0.8              # rad/s
    segment_min: float = 2.0        # s between new targets
    segment_max: float = 8.0
    p_stop: float = 0.1             # chance a segment is a stop
    p_spin: float = 0.05            # chance a segment is a turn in place
    accel_max: float = 0.8          # m/s^2
    alpha_max: float = 1.5          # rad/s^2
    arena_half: float = 0.0         # m; 0 disables the boundary
    margin: float = 10.0            # m; start turning back this far from the edge
    k_heading: float = 1.5          # turn-back heading gain


# Named driving profiles: overrides of DriveParams. `aggressive` is the manoeuvre stress
# test: harder accelerations, sharper and faster turns, short segments, frequent stops
# and spins, and speeds above the nominal training range (v_max 1.5 m/s). Recorded with
# no disturbances, it measures false alarms caused by manoeuvres rather than faults.
PROFILES = {
    'nominal': {},
    'aggressive': {'v_max': 2.2, 'w_max': 1.5, 'accel_max': 2.0, 'alpha_max': 4.0,
                   'segment_min': 1.0, 'segment_max': 3.0, 'p_stop': 0.15, 'p_spin': 0.15},
}


def profile_params(name: str, base: DriveParams | None = None) -> DriveParams:
    if name not in PROFILES:
        raise ValueError(f'unknown driving profile {name!r}; known: {sorted(PROFILES)}')
    return replace(base or DriveParams(), **PROFILES[name])


class RandomDriver:

    def __init__(self, params: DriveParams | None = None, seed: int = 0):
        self.p = params or DriveParams()
        self.rng = np.random.default_rng(seed)
        self.v = self.w = 0.0
        self.target = (0.0, 0.0)
        self.next_change = 0.0
        self.last_t = None
        self.returning = False

    def _draw(self, t):
        p, r = self.p, self.rng
        u = r.random()
        if u < p.p_stop:
            self.target = (0.0, 0.0)
        elif u < p.p_stop + p.p_spin:
            self.target = (0.0, float(r.choice([-1, 1]) * r.uniform(0.3, 1.0) * p.w_max))
        else:
            self.target = (float(r.uniform(p.v_min, p.v_max)), float(r.uniform(-p.w_max, p.w_max)))
        self.next_change = t + r.uniform(p.segment_min, p.segment_max)

    def _boundary(self, pose):
        """Override the target while outside the safe area (with hysteresis)."""
        p = self.p
        if p.arena_half <= 0.0 or pose is None:
            return None
        x, y, yaw = pose
        reach = max(abs(x), abs(y))
        if reach > p.arena_half - p.margin:
            self.returning = True
        elif reach < p.arena_half - 2.0 * p.margin:
            self.returning = False
        if not self.returning:
            return None
        err = wrap_angle(np.arctan2(-y, -x) - yaw)
        w = float(np.clip(p.k_heading * err, -p.w_max, p.w_max))
        v = p.v_min if abs(err) > np.pi / 2 else 0.5 * (p.v_min + p.v_max)
        return v, w

    def command(self, t: float, pose=None) -> tuple[float, float]:
        """Velocity command at time ``t`` [s]; ``pose`` = (x, y, yaw) or None."""
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        if t >= self.next_change:
            self._draw(t)
        v_t, w_t = self._boundary(pose) or self.target
        self.v += float(np.clip(v_t - self.v, -self.p.accel_max * dt, self.p.accel_max * dt))
        self.w += float(np.clip(w_t - self.w, -self.p.alpha_max * dt, self.p.alpha_max * dt))
        return self.v, self.w
