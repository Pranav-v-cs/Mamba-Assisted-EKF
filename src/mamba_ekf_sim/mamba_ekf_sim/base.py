"""Realistic differential-drive base: motor model, wheel set-points and encoder odometry.

Gazebo's DiffDrive system sets the wheel joint velocities directly: the wheels follow
the command instantly whatever the load, and the odometry repeats the command. A real
base has motors with limited torque behind a velocity loop, a driver that rate-limits
the set-points, and encoders with finite resolution. This module holds the parts that
do not need ROS or Gazebo, so they can be unit-tested:

- ``MotorParams`` / ``sample_motor``: per-run motor, payload and driver parameters,
  drawn from a seed so each run is a different robot. The payload changes how the
  base responds to commands; a sequence model can infer it from the response history,
  a static map from the current inputs cannot.
- ``motor_model_sdf``: rewrites the robot SDF: a field-robot mass (base + payload),
  gearbox friction on the wheel joints, and DiffDrive replaced by one Gazebo
  JointController per wheel in force mode (velocity PI loop with a torque limit, so the
  wheels lag the set-point, sag on climbs, stall at low speed and can slip).
- ``SetpointLimiter`` and ``EncoderOdometry``: the base driver's logic (see base_driver).
"""

import math
import re
from dataclasses import asdict, dataclass

import numpy as np

WHEEL_JOINTS = ('left_wheel_joint', 'right_wheel_joint')


@dataclass
class MotorParams:
    wheel_radius: float = 0.08        # m, true radius (matches the SDF)
    wheel_separation: float = 0.4     # m
    base_mass: float = 15.0           # kg, chassis + battery
    payload: float = 10.0             # kg, varies per run (sample_motor)
    torque_max: float = 2.5           # N m per wheel (current limit): ~2.5 m/s^2 on the
                                      # flat at 25 kg, saturates on climbs above ~12 deg
    p_gain: float = 0.3               # N m per rad/s, velocity loop (time constant
    i_gain: float = 0.6               # N m per rad    ~ wheel-reflected inertia / p_gain)
    joint_damping: float = 0.05       # N m per rad/s, gearbox viscous friction
    joint_friction: float = 0.15      # N m, gearbox Coulomb friction (stiction)
    accel_max: float = 1.5            # m/s^2, driver set-point ramp (linear)
    alpha_max: float = 3.0            # rad/s^2, driver set-point ramp (angular)
    encoder_cpr: int = 2048           # counts per wheel revolution (after quadrature)
    radius_error: float = 0.0         # relative error of the radius the driver assumes
    separation_error: float = 0.0     # relative error of the separation it assumes
    cmd_timeout: float = 0.5          # s without /cmd_vel -> stop
    odom_rate: float = 50.0           # Hz
    setpoint_rate: float = 100.0      # Hz

    def to_dict(self) -> dict:
        return asdict(self)


def sample_motor(seed: int) -> MotorParams:
    """Per-run variation of a nominal base: payload 0-20 kg, motor strength, tuning and
    gearbox friction +-20 %, wheel calibration within +-0.5 % (radius) and +-1 % (track
    width)."""
    rng = np.random.default_rng([seed, 0x6D6F746F72])       # independent of other seeds
    base = MotorParams()
    return MotorParams(
        payload=float(rng.uniform(0.0, 20.0)),
        joint_damping=float(base.joint_damping * rng.uniform(0.8, 1.2)),
        joint_friction=float(base.joint_friction * rng.uniform(0.8, 1.2)),
        torque_max=float(base.torque_max * rng.uniform(0.8, 1.2)),
        p_gain=float(base.p_gain * rng.uniform(0.8, 1.2)),
        i_gain=float(base.i_gain * rng.uniform(0.8, 1.2)),
        radius_error=float(rng.uniform(-0.005, 0.005)),
        separation_error=float(rng.uniform(-0.01, 0.01)),
    )


_DIFF_DRIVE = re.compile(r'\s*<plugin[^>]*gz::sim::systems::DiffDrive.*?</plugin>', re.S)
_BASE_INERTIAL = re.compile(r'(<link name="base_link">\s*<inertial>\s*)<mass>([^<]+)</mass>'
                            r'\s*<inertia>(.*?)</inertia>', re.S)


def motor_model_sdf(sdf: str, params: MotorParams, model: str = 'diff_bot') -> str:
    """The robot SDF with DiffDrive replaced by force-mode JointControllers, the base
    mass set to base_mass + payload (inertia scaled with it) and gearbox friction on
    the wheel joints."""
    if not _DIFF_DRIVE.search(sdf):
        raise ValueError('robot SDF has no DiffDrive plugin to replace')
    match = _BASE_INERTIAL.search(sdf)
    if not match:
        raise ValueError('robot SDF has no base_link inertial block')
    mass = params.base_mass + params.payload
    scale = mass / float(match.group(2))
    inertia = re.sub(r'<(i\w\w)>([^<]+)</\1>',
                     lambda m: f'<{m.group(1)}>{float(m.group(2)) * scale:.6g}</{m.group(1)}>',
                     match.group(3))
    sdf = sdf[:match.start()] + (f'{match.group(1)}<mass>{mass:.6g}</mass>\n'
                                 f'        <inertia>{inertia}</inertia>') + sdf[match.end():]
    for joint in WHEEL_JOINTS:
        pattern = re.compile(rf'(<joint name="{joint}" type="revolute">.*?<axis><xyz>[^<]*</xyz>)'
                             r'(</axis>)', re.S)
        sdf, n = pattern.subn(
            lambda m: (f'{m.group(1)}<dynamics><damping>{params.joint_damping:.6g}</damping>'
                       f'<friction>{params.joint_friction:.6g}</friction></dynamics>'
                       f'{m.group(2)}'), sdf, count=1)
        if n != 1:
            raise ValueError(f'robot SDF has no revolute joint {joint} with an axis')
    controllers = ''.join(f'''
    <plugin filename="gz-sim-joint-controller-system" name="gz::sim::systems::JointController">
      <joint_name>{joint}</joint_name>
      <topic>/model/{model}/joint/{joint}/cmd_vel</topic>
      <use_force_commands>true</use_force_commands>
      <p_gain>{params.p_gain:.6g}</p_gain>
      <i_gain>{params.i_gain:.6g}</i_gain>
      <d_gain>0</d_gain>
      <i_max>{params.torque_max:.6g}</i_max>
      <i_min>{-params.torque_max:.6g}</i_min>
      <cmd_max>{params.torque_max:.6g}</cmd_max>
      <cmd_min>{-params.torque_max:.6g}</cmd_min>
    </plugin>''' for joint in WHEEL_JOINTS)
    return _DIFF_DRIVE.sub(lambda _: controllers, sdf, count=1)


def wheel_speeds(v: float, w: float, radius: float, separation: float) -> tuple[float, float]:
    """Body velocity (v, w) -> wheel angular velocities (left, right) [rad/s]."""
    return (v - w * separation / 2) / radius, (v + w * separation / 2) / radius


class SetpointLimiter:
    """Rate-limits (v, w) like a motor driver's acceleration ramp, and stops the robot
    when commands stop arriving."""

    def __init__(self, params: MotorParams):
        self.p = params
        self.v = self.w = 0.0
        self.target = (0.0, 0.0)
        self.last_cmd_t = None

    def command(self, t: float, v: float, w: float):
        self.target = (float(v), float(w))
        self.last_cmd_t = t

    def update(self, t: float, dt: float) -> tuple[float, float]:
        v_t, w_t = self.target
        if self.last_cmd_t is None or t - self.last_cmd_t > self.p.cmd_timeout:
            v_t = w_t = 0.0
        self.v += float(np.clip(v_t - self.v, -self.p.accel_max * dt, self.p.accel_max * dt))
        self.w += float(np.clip(w_t - self.w, -self.p.alpha_max * dt, self.p.alpha_max * dt))
        return self.v, self.w


class EncoderOdometry:
    """Wheel odometry from quantised encoder counts, with the driver's (slightly wrong)
    idea of the wheel radius and separation."""

    def __init__(self, params: MotorParams):
        self.p = params
        self.radius = params.wheel_radius * (1.0 + params.radius_error)
        self.separation = params.wheel_separation * (1.0 + params.separation_error)
        self.counts = None
        self.t = None
        self.x = self.y = self.yaw = 0.0
        self.v = self.w = 0.0

    def ticks(self, angle: float) -> int:
        return math.floor(angle * self.p.encoder_cpr / (2 * math.pi))

    def update(self, t: float, left_angle: float, right_angle: float) -> bool:
        """Feed wheel joint angles [rad] at time ``t`` [s]. Returns True when a new
        odometry sample (at ``odom_rate``) is available in v, w, x, y, yaw."""
        counts = (self.ticks(left_angle), self.ticks(right_angle))
        if self.counts is None:
            self.counts, self.t = counts, t
            return False
        dt = t - self.t
        if dt < 1.0 / self.p.odom_rate - 1e-9:
            return False
        per_count = 2 * math.pi / self.p.encoder_cpr * self.radius
        d_left = (counts[0] - self.counts[0]) * per_count
        d_right = (counts[1] - self.counts[1]) * per_count
        self.counts, self.t = counts, t
        ds, dyaw = (d_left + d_right) / 2, (d_right - d_left) / self.separation
        self.x += ds * math.cos(self.yaw + dyaw / 2)
        self.y += ds * math.sin(self.yaw + dyaw / 2)
        self.yaw = math.atan2(math.sin(self.yaw + dyaw), math.cos(self.yaw + dyaw))
        self.v, self.w = ds / dt, dyaw / dt
        return True
