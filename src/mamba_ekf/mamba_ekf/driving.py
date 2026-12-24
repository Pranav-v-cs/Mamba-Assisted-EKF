"""Seeded random driving for data collection.

The robot follows piecewise-constant velocity targets drawn at random intervals
(including occasional stops and turns in place, so the dynamics model sees the full
operating range), approached with acceleration limits like a real base controller.
Near the edge of the terrain it turns back towards the centre.

Profile ``rosario`` (``mode='rows'``) drives like the Rosario dataset instead: straight
passes along crop rows at a steady speed with small operator corrections, and at each
headland a 180 deg turn onto the next pass: mostly one wide forward U-turn arc, and
with probability ``p_kturn`` a K-turn within the Ackermann turning radius (forward arc,
stop, short reverse arc, stop, forward arc). Calibrated against Rosario v1 (sequences
02 and 04): speed median 1.14 m/s, reversing < 1% of the time.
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
    mode: str = 'random'            # 'random' | 'rows' (Rosario-style passes)
    row_length_min: float = 20.0    # m (rows): pass length, cut short by the arena edge
    row_length_max: float = 60.0
    row_speed_min: float = 1.0      # m/s (rows): speed along a pass (Rosario v1
    row_speed_max: float = 1.7      # odometry: 1.0-1.7 m/s in the furrows)
    row_wander: float = 0.03        # rad/s (rows): operator steering corrections
    row_speed_wander: float = 0.0   # m/s (rows): operator throttle wander (std)
    row_speed_tau: float = 1.0      # s (rows): its correlation time
    turn_radius: float = 5.0        # m (rows): K-turn arc radius (Ackermann >= 4.7 m)
    p_kturn: float = 1.0            # (rows): chance a headland turn is a K-turn
    uturn_radius_min: float = 5.0   # m (rows): radius of a forward U-turn
    uturn_radius_max: float = 8.0
    turn_speed: float = 0.6         # m/s (rows): forward speed in the headland
    reverse_speed: float = 0.4      # m/s (rows): reversing speed in the headland
    curvature_max: float = 0.21     # 1/m (rows): |w| <= curvature_max * |v| (Ackermann:
                                    # tan(19 deg) / 1.6 m = 0.215)


# Named driving profiles: overrides of DriveParams. `aggressive` is the manoeuvre stress
# test: harder accelerations, sharper and faster turns, short segments, frequent stops
# and spins, and speeds above the nominal training range (v_max 1.5 m/s). Recorded with
# no disturbances, it measures false alarms caused by manoeuvres rather than faults.
PROFILES = {
    'nominal': {},
    'aggressive': {'v_max': 2.2, 'w_max': 1.5, 'accel_max': 2.0, 'alpha_max': 4.0,
                   'segment_min': 1.0, 'segment_max': 3.0, 'p_stop': 0.15, 'p_spin': 0.15},
    # Rosario dataset style: rows and headland K-turns, gentle ramps (the real robot
    # drove the furrows at 1.0-1.7 m/s with steering within about +-12 deg).
    # Speeds, row lengths and the share of K-turns calibrated on Rosario v1 sequences
    # 02+04 (fault-free stretches): speed p5/p50/p95 0.62/1.14/1.40 m/s, reversing
    # 0.5% of the time, ~100 m passes. Use with terrain of >= 150 m (generate_world
    # --size 150 --amplitude 1: near-flat, like the Rosario field) so the passes fit.
    'rosario': {'mode': 'rows', 'accel_max': 0.6, 'alpha_max': 0.5, 'w_max': 0.35,
                'row_speed_min': 1.0, 'row_speed_max': 1.4, 'row_length_min': 50.0,
                'row_length_max': 110.0, 'p_kturn': 0.25, 'turn_speed': 0.7,
                # real speed wobbles +-0.1 m/s^2 over 1 s (radio throttle); turn rate
                # median 0.022 rad/s along the rows
                'row_speed_wander': 0.08, 'row_wander': 0.02},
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
        # rows mode
        self.phase = None               # 'row' | list of headland segments
        self.dr = (0.0, 0.0, 0.0)       # dead-reckoned pose when no pose is given
        self.psi0 = None                # row axis
        self.row_sign = 1.0             # +1 along psi0, -1 against
        self.shift = 1.0                # side the next pass lies on
        self.row_v = self.row_len = self.row_start = 0.0
        self.wander = 0.0
        self.speed_wander = 0.0
        self.seg_ref = None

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

    # ---------------------------------------------------------------- rows mode
    def _start_row(self, pose):
        p, r = self.p, self.rng
        self.phase = 'row'
        self.row_v = float(r.uniform(p.row_speed_min, p.row_speed_max))
        self.row_len = float(r.uniform(p.row_length_min, p.row_length_max))
        self.row_start = self._along(pose)

    def _along(self, pose):
        x, y, _ = pose
        return self.row_sign * (np.cos(self.psi0) * x + np.sin(self.psi0) * y)

    def _start_turn(self, pose):
        """Headland K-turn: segments of (v, w, yaw to turn [rad] or stop time [s])."""
        p, r = self.p, self.rng
        x, y, _ = pose
        lateral = -np.sin(self.psi0) * x + np.cos(self.psi0) * y
        if p.arena_half > 0 and self.shift * lateral > p.arena_half - p.margin - 2 * max(p.turn_radius, p.uturn_radius_max):
            self.shift = -self.shift
        turn = self.shift * self.row_sign            # +1 = turn left
        self.seg_ref = None
        if r.random() >= p.p_kturn:                  # one wide forward U-turn
            radius = r.uniform(p.uturn_radius_min, p.uturn_radius_max)
            self.phase = [('arc', p.turn_speed, turn * p.turn_speed / radius, np.pi)]
            self.row_sign = -self.row_sign
            return
        a1 = np.radians(r.uniform(95.0, 130.0))
        a2 = np.radians(r.uniform(25.0, 60.0))
        a3 = max(np.pi - a1 - a2, 0.0)
        w_fwd = turn * p.turn_speed / p.turn_radius
        w_rev = turn * p.reverse_speed / p.turn_radius
        self.phase = [('arc', p.turn_speed, w_fwd, a1),
                      ('stop', 0.0, 0.0, float(r.uniform(0.5, 1.5))),
                      ('arc', -p.reverse_speed, w_rev, a2),
                      ('stop', 0.0, 0.0, float(r.uniform(0.5, 1.5))),
                      ('arc', p.turn_speed, w_fwd, a3)]
        self.seg_ref = None
        self.row_sign = -self.row_sign

    def _rows(self, t, pose):
        p = self.p
        if self.psi0 is None:
            self.psi0 = float(pose[2])
            self._start_row(pose)
        if self.phase == 'row':
            if (self._along(pose) - self.row_start >= self.row_len
                    or (p.arena_half > 0 and self._along(pose) > p.arena_half - p.margin)):
                self._start_turn(pose)
            else:
                heading = self.psi0 + (0.0 if self.row_sign > 0 else np.pi)
                self.wander += (-self.wander * 0.2 + p.row_wander * self.rng.normal()) * 0.05
                w = p.k_heading * wrap_angle(heading - pose[2]) + self.wander
                if p.row_speed_wander > 0:          # Ornstein-Uhlenbeck, per 0.05 s call
                    a = 0.05 / p.row_speed_tau
                    self.speed_wander += (-a * self.speed_wander + p.row_speed_wander
                                          * np.sqrt(2 * a) * self.rng.normal())
                    lim = 2.5 * p.row_speed_wander
                    self.speed_wander = float(np.clip(self.speed_wander, -lim, lim))
                return self.row_v + self.speed_wander, float(np.clip(w, -p.w_max, p.w_max))
        while self.phase:
            kind, v, w, amount = self.phase[0]
            if self.seg_ref is None:
                self.seg_ref = [t, float(pose[2]), 0.0]   # start, last yaw, turned
            ref = self.seg_ref
            ref[2] += abs(wrap_angle(float(pose[2]) - ref[1]))   # accumulate: arcs may
            ref[1] = float(pose[2])                               # reach 180 deg
            done = t - ref[0] >= amount if kind == 'stop' else ref[2] >= amount
            if not done:
                return v, w
            self.phase.pop(0)
            self.seg_ref = None
        self._start_row(pose)
        return self.row_v, 0.0

    def _dead_reckon(self, dt):
        x, y, yaw = self.dr
        self.dr = (x + self.v * np.cos(yaw) * dt, y + self.v * np.sin(yaw) * dt,
                   float(wrap_angle(yaw + self.w * dt)))

    def command(self, t: float, pose=None) -> tuple[float, float]:
        """Velocity command at time ``t`` [s]; ``pose`` = (x, y, yaw) or None."""
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        if self.p.mode == 'rows':
            self._dead_reckon(dt)
            v_t, w_t = self._rows(t, pose if pose is not None else self.dr)
        else:
            if t >= self.next_change:
                self._draw(t)
            v_t, w_t = self._boundary(pose) or self.target
        self.v += float(np.clip(v_t - self.v, -self.p.accel_max * dt, self.p.accel_max * dt))
        self.w += float(np.clip(w_t - self.w, -self.p.alpha_max * dt, self.p.alpha_max * dt))
        if self.p.mode == 'rows':
            k = self.p.curvature_max * abs(self.v)
            self.w = float(np.clip(self.w, -k, k))
        return self.v, self.w
