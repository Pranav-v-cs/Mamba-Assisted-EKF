"""Scheduled sensor disturbances for robustness experiments.

A scenario is a list of timed events (seconds since the first sensor message):

    seed: 0
    events:
      - {type: wheel_slip, start: 30, duration: 10, v_factor: 1.6}
      - {type: gps_dropout, start: 60, duration: 15}

Each event modifies or drops the matching sensor's readings while active. The
event ``name`` (defaults to its type) is what gets published as a label.

A parameter given as ``[low, high]`` is drawn uniformly once per event from the
scenario seed (e.g. how far a tyre deflates). Long-memory faults (PERSISTENT types)
may omit ``duration``: they then last until the end of the run, and so does their
label, which always covers the whole affected interval.
"""

from dataclasses import dataclass, field

import numpy as np
import yaml

from mamba_ekf.geo import EARTH_RADIUS

# Label-only types found in real data (never injected): sensor each one affects.
NATURAL_EVENT_SENSORS = {
    'wheel_slip_natural': 'wheel',     # odometry speed disagrees with RTK speed
    'wheel_yaw_natural':  'wheel',     # odometry turn rate disagrees with RTK turn rate
}


def event_sensor(etype):
    """Sensor an event type affects, for injected and label-only types alike."""
    if etype in EVENT_TYPES:
        return EVENT_TYPES[etype][0]
    return NATURAL_EVENT_SENSORS.get(etype)


# type -> (sensor, default parameters)
EVENT_TYPES = {
    'wheel_slip':    ('wheel', {'v_factor': 1.5, 'w_factor': 1.0}),
    # mud: wheel spin grows with speed (v_meas = v (base + k_speed |v|)), plus sinkage
    # fluctuation; friction-only simulation cannot produce this
    'mud_slip':      ('wheel', {'base': 1.15, 'k_speed': 0.4, 'w_factor': 1.2,
                                'noise_std': 0.05}),
    'wheel_noise':   ('wheel', {'v_std': 0.2, 'w_std': 0.2}),
    'wheel_stuck':   ('wheel', {}),      # encoder reports zero motion
    'wheel_dropout': ('wheel', {}),      # no wheel messages
    'gps_dropout':   ('gps', {}),
    'gps_noise':     ('gps', {'std': 5.0}),
    'gps_bias':      ('gps', {'east': 5.0, 'north': 0.0}),
    'imu_bias':      ('imu', {'gyro': 0.05, 'accel': 0.5}),
    'imu_noise':     ('imu', {'gyro_std': 0.1, 'accel_std': 1.0}),
    'vibration':     ('imu', {'gyro_amplitude': 0.2, 'accel_amplitude': 2.0,
                              'frequency': 15.0}),
    # Long-memory faults: slow or persistent changes that a short residual window
    # absorbs. Tyre deflation: the rolling radius shrinks by radius_error (ramped
    # linearly from 0 over `ramp` s, then held), so encoder odometry over-reads speed
    # and turn rate by 1 / (1 + radius_error).
    'tyre_deflation': ('wheel', {'radius_error': [-0.06, -0.03], 'ramp': 240.0}),
    # Payload change: the wheels' response to the commands becomes weaker and slower
    # (heavier load on torque-limited motors), modelled on the wheel channel as a gain
    # and a first-order lag with time constant `tau` [s], blended in over `ramp` s.
    # Offline injection cannot change the robot's motion, so against ground truth and
    # the IMU this is a persistent wheel-odometry fault.
    'payload_change': ('wheel', {'gain': [0.75, 0.9], 'tau': [0.3, 0.8], 'ramp': 3.0}),
}
PERSISTENT = {'tyre_deflation', 'payload_change'}   # `duration` optional (until the end)


@dataclass
class Event:
    type: str
    start: float
    duration: float
    name: str = ''
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.type not in EVENT_TYPES:
            raise ValueError(f'unknown disturbance type {self.type!r}; '
                             f'expected one of {sorted(EVENT_TYPES)}')
        defaults = EVENT_TYPES[self.type][1]
        unknown = set(self.params) - set(defaults)
        if unknown:
            raise ValueError(f'{self.type}: unknown parameters {sorted(unknown)}')
        self.params = {**defaults, **self.params}
        self.name = self.name or self.type

    @property
    def sensor(self) -> str:
        return EVENT_TYPES[self.type][0]

    @property
    def end(self) -> float:
        return self.start + self.duration

    def active(self, t: float) -> bool:
        return self.start <= t < self.end


class DisturbanceInjector:
    """Applies a scenario to sensor readings. ``t`` is relative to scenario start."""

    def __init__(self, events: list[Event], seed: int = 0):
        self.events = sorted(events, key=lambda e: e.start)
        self.rng = np.random.default_rng(seed)
        # [low, high] parameters: one draw per event, from its own stream, so the
        # per-sample noise stream (self.rng) is the same as without them
        for k, e in enumerate(self.events):
            draw = np.random.default_rng([int(seed) & 0xFFFFFFFF, 7919, k])
            for key, value in e.params.items():
                if isinstance(value, (list, tuple)):
                    if len(value) != 2:
                        raise ValueError(f'{e.type}.{key}: give a value or [low, high]')
                    e.params[key] = float(draw.uniform(*map(float, value)))
        self._lag = {}               # payload_change filter state per event: (t, v, w)

    @classmethod
    def from_dict(cls, cfg: dict) -> 'DisturbanceInjector':
        events = []
        for raw in cfg.get('events') or []:
            raw = dict(raw)
            etype = raw.pop('type')
            if 'duration' not in raw and etype not in PERSISTENT:
                raise ValueError(f'{etype}: missing duration (only {sorted(PERSISTENT)} '
                                 'may last until the end of the run)')
            events.append(Event(type=etype, start=float(raw.pop('start')),
                                duration=float(raw.pop('duration', float('inf'))),
                                name=raw.pop('name', ''), params=raw))
        return cls(events, seed=cfg.get('seed', 0))

    @classmethod
    def from_yaml(cls, path: str) -> 'DisturbanceInjector':
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def active(self, t: float, sensor: str | None = None) -> list[Event]:
        return [e for e in self.events
                if e.active(t) and (sensor is None or e.sensor == sensor)]

    def active_names(self, t: float) -> list[str]:
        return [e.name for e in self.active(t)]

    def active_types(self, t: float) -> list[str]:
        return [e.type for e in self.active(t)]

    # ------------------------------------------------------------------ sensors
    def imu(self, t: float, gyro_z: float, accel_x: float) -> tuple[float, float]:
        for e in self.active(t, 'imu'):
            p = e.params
            if e.type == 'imu_bias':
                gyro_z += p['gyro']
                accel_x += p['accel']
            elif e.type == 'imu_noise':
                gyro_z += self.rng.normal(0.0, p['gyro_std'])
                accel_x += self.rng.normal(0.0, p['accel_std'])
            elif e.type == 'vibration':
                phase = np.sin(2.0 * np.pi * p['frequency'] * t)
                gyro_z += p['gyro_amplitude'] * (phase + self.rng.normal(0.0, 0.5))
                accel_x += p['accel_amplitude'] * (phase + self.rng.normal(0.0, 0.5))
        return gyro_z, accel_x

    def wheel(self, t: float, v: float, w: float) -> tuple[float, float] | None:
        for e in self.active(t, 'wheel'):
            p = e.params
            if e.type == 'wheel_dropout':
                return None
            if e.type == 'wheel_stuck':
                v, w = 0.0, 0.0
            elif e.type == 'wheel_slip':
                v, w = v * p['v_factor'], w * p['w_factor']
            elif e.type == 'mud_slip':
                factor = (p['base'] + p['k_speed'] * abs(v)) \
                    * (1.0 + self.rng.normal(0.0, p['noise_std']))
                v, w = v * factor, w * p['w_factor']
            elif e.type == 'wheel_noise':
                v += self.rng.normal(0.0, p['v_std'])
                w += self.rng.normal(0.0, p['w_std'])
            elif e.type == 'tyre_deflation':
                err = p['radius_error'] * self._ramp(e, t)
                v, w = v / (1.0 + err), w / (1.0 + err)
            elif e.type == 'payload_change':
                v, w = self._payload(e, t, v, w)
        return v, w

    @staticmethod
    def _ramp(e: Event, t: float) -> float:
        """0 -> 1 linearly over the event's ``ramp`` seconds, then 1."""
        ramp = e.params.get('ramp', 0.0)
        return 1.0 if ramp <= 0 else float(np.clip((t - e.start) / ramp, 0.0, 1.0))

    def _payload(self, e: Event, t: float, v: float, w: float) -> tuple[float, float]:
        p = e.params
        state = self._lag.get(id(e))
        if state is None or t < state[0]:
            yv, yw = v, w                         # start from the current reading
        else:
            k = 1.0 - np.exp(-(t - state[0]) / max(p['tau'], 1e-6))
            yv = state[1] + k * (p['gain'] * v - state[1])
            yw = state[2] + k * (p['gain'] * w - state[2])
        self._lag[id(e)] = (t, yv, yw)
        a = self._ramp(e, t)
        return (1.0 - a) * v + a * yv, (1.0 - a) * w + a * yw

    def gps(self, t: float, lat: float, lon: float) -> tuple[float, float] | None:
        east = north = 0.0
        for e in self.active(t, 'gps'):
            p = e.params
            if e.type == 'gps_dropout':
                return None
            if e.type == 'gps_bias':
                east += p['east']
                north += p['north']
            elif e.type == 'gps_noise':
                east += self.rng.normal(0.0, p['std'])
                north += self.rng.normal(0.0, p['std'])
        lat_out = lat + np.degrees(north / EARTH_RADIUS)
        lon_out = lon + np.degrees(east / (EARTH_RADIUS * np.cos(np.radians(lat))))
        return float(lat_out), float(lon_out)
