"""Simulated Rosario robot (sim.launch.py base:=rosario): model, driver logic, odometry.

The Rosario dataset (Pire et al., IJRR 2019) was recorded by CIFASIS's weed-removal
robot: four wheels, each driven by its own brushless hub motor, and front wheels
steered by a stepper motor with a reduction (Ackermann). This module holds the parts
that need neither ROS nor Gazebo, so they can be unit-tested:

- ``RosarioParams`` / ``sample_rosario``: the true physical robot (geometry, mass,
  motors, steering, tyre-soil contact, IMU noise) and the constants its odometry
  pipeline *believes*, drawn per run from a seed.
- ``rosario_model_sdf``: the robot SDF, generated from the parameters (the nominal
  robot is checked in as models/rosario_bot/model.sdf).
- ``cmd_to_ackermann``, ``steering_angles``, ``wheel_setpoints``: /cmd_vel (v, w) to
  a steering angle and per-wheel speed set-points (electronic differential).
- ``AckermannCommander``: the driver's speed ramp and stepper-rate-limited steering.
- ``HallSpeed`` / ``RosarioOdometry``: the robot's /odom exactly as the dataset's
  create_bagfile.py made it (CIFASIS/dataset-processing): integer rpm of the two rear
  wheels from Hall sensors, averaged (outliers above 70 rpm dropped), times
  pi * 0.57 / 60; a direction flag from the motor command (not measured: braking
  reads as reversing); the steering encoder in "bearing" units of 0.2 deg with a
  +5.67 unit offset; yaw rate v / 1.6 * tan(0.95 * delta); 10 Hz, fixed dt 0.1 s.

Sources for the numbers: see the field comments of RosarioParams.
"""

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

MODEL = 'diff_bot'          # spawn name: ground_truth and the topics expect it
WHEELS = ('front_left', 'front_right', 'rear_left', 'rear_right')
WHEEL_JOINTS = tuple(f'{w}_wheel_joint' for w in WHEELS)
STEER_JOINTS = ('front_left_steer_joint', 'front_right_steer_joint')
GRAVITY = 9.81
DEG = math.pi / 180


@dataclass
class RosarioParams:
    # --- true geometry -------------------------------------------------------------
    # Wheelbase 1.6 m and wheel diameter 0.57 m: Pire et al. 2019 (v2 paper: 1.65 m).
    wheelbase: float = 1.6             # m
    wheel_radius: float = 0.285        # m, true rolling radius (varies with sinkage)
    wheel_width: float = 0.10          # m, narrow e-bike/moped-type tyres (photos)
    # Not published. Estimated from the v2 photo (robot straddling soybean rows,
    # wheels in the furrows): the solar-panel top is ~2.2 wheel diameters wide and the
    # wheels sit just inside it; with 0.52 m row spacing that is 2-3 rows -> ~1.3 m.
    track: float = 1.3                 # m
    # --- true mass ----------------------------------------------------------------
    # Not published. Portal frame, two solar panels, lead-acid batteries, four hub
    # motors (~7 kg each with wheel), stepper, sprayer tanks: ~110 kg + tank payload.
    base_mass: float = 110.0           # kg, chassis + panels + batteries
    payload: float = 15.0              # kg, tank fill etc., varies per run
    com_x: float = 0.8                 # m ahead of the rear axle (centre of wheelbase)
    com_z: float = 0.45                # m above the rear axle (panels high up)
    wheel_mass: float = 7.0            # kg, wheel + hub motor
    # --- drive motors (one per wheel) -----------------------------------------------
    # e-bike-class hub motors peak at 40-80 N m; 60 N m lets the 130 kg robot climb the
    # ~15 deg slopes of the generated terrain (30 N m stalled on them)
    torque_max: float = 60.0           # N m per wheel (hub-motor current limit)
    p_gain: float = 15.0               # N m per rad/s, velocity loop
    i_gain: float = 30.0               # N m per rad
    joint_damping: float = 0.5         # N m per rad/s, motor/bearing viscous loss
    gearbox_friction: float = 1.0      # N m, motor cogging + bearing Coulomb friction
    rolling_resistance: float = 0.08   # c_rr on soil; adds c_rr * N * r to the joint friction
    # --- steering (stepper with reduction, position-controlled) ---------------------
    steer_max: float = 19.0 * DEG      # rad (v1 paper +-19 deg; v2: +0.58 rad)
    steer_min: float = -19.0 * DEG     # rad (v2: -0.72 rad)
    steer_rate_max: float = 20.0 * DEG  # rad/s; up to ~20 deg/s in the v1 odometry
    # --- tyre-soil contact (DART: mu along fdir1 = wheel axis, mu2 rolling direction) ---
    mu_long: float = 0.8               # longitudinal Coulomb friction (min with ground mu)
    mu_lat: float = 0.7                # lateral
    slip_long: float = 0.05            # unitless slip compliance (WheelSlip system):
    slip_lat: float = 0.15             # slip ratio / angle per unit (force / normal force)
    # --- driver ---------------------------------------------------------------------
    accel_max: float = 0.8             # m/s^2, speed ramp
    cmd_timeout: float = 0.5           # s without /cmd_vel -> stop
    setpoint_rate: float = 100.0       # Hz
    v_eps: float = 0.1                 # m/s; below, steering follows w as if at v_eps
    driver_track: float = 1.3          # m, track the electronic differential assumes
    # --- odometry pipeline: hardware ------------------------------------------------
    hall_cpr: int = 48                 # Hall states per wheel rev (v2: +-7.5 deg)
    hall_window: float = 0.2           # s, controller speed-estimate window
    hall_timeout: float = 0.5          # s without an edge -> 0 rpm
    steer_offset_error: float = 0.0    # rad, true straight-ahead vs believed offset
    steer_scale_error: float = 0.0     # relative error of the encoder scale
    # Speed jitter of the rpm reading (wheel bounce in the furrows, uneven Hall edge
    # spacing), relative std per 10 Hz sample, common to both rear wheels. Calibrated
    # on Rosario v1 02+04: their wheel speed has ~0.05 m/s more sample-to-sample
    # noise than the Hall model alone gives at ~1.1 m/s.
    rpm_jitter: float = 0.0
    # --- odometry pipeline: create_bagfile.py constants (believed) --------------------
    odom_rate: float = 10.0            # Hz
    odom_dt: float = 0.1               # s, fixed dt of the pose integration
    odom_wheel_diameter: float = 0.57  # m
    odom_wheelbase: float = 1.6        # m
    k_factor: float = 0.95             # tan(k * delta)
    rpm_outlier: float = 70.0          # rpm, readings above are dropped
    steer_units_deg: float = 0.2       # deg per bearing unit (100 = 20 deg right)
    steer_offset_units: float = 5.67   # bearing units added before scaling
    # --- IMU (LSM6DS0 class, 140 Hz, at the camera) ---------------------------------
    # Pose from calibration0X.yaml (position_imu_baselink); the IMU frame is aligned
    # with base_link here (the converter rotates the real IMU into base_link).
    imu_rate: float = 140.0            # Hz
    imu_x: float = 1.96
    imu_y: float = -0.017
    imu_z: float = 1.02                # m above the rear axle
    gyro_noise: float = 0.0045         # rad/s per sample (~0.03 dps/sqrt(Hz) at 140 Hz)
    gyro_bias: float = 0.005           # rad/s, per-run bias std (after offset removal)
    accel_noise: float = 0.02          # m/s^2 per sample (~230 ug/sqrt(Hz))
    accel_bias: float = 0.05           # m/s^2, per-run bias std
    # --- GPS for the filter (at base_link, like the converter's synthetic GPS) ------
    gps_rate: float = 10.0             # Hz
    gps_std_deg: float = 9.0e-6        # ~1 m horizontal (see diff_bot model.sdf)

    def to_dict(self) -> dict:
        return asdict(self)

    def normal_forces(self) -> tuple[float, float]:
        """Static normal force per front wheel and per rear wheel [N]."""
        weight = (self.base_mass + self.payload + 4 * self.wheel_mass) * GRAVITY
        front = weight * self.com_x / self.wheelbase / 2
        return front, weight / 2 - front


def sample_rosario(seed: int) -> RosarioParams:
    """Per-run variation of the nominal robot. The believed odometry constants stay at
    the dataset's values; the physical robot and the sensor errors vary."""
    rng = np.random.default_rng([seed, 0x726F7361])         # independent of other seeds
    b = RosarioParams()
    u = lambda lo, hi: float(rng.uniform(lo, hi))            # noqa: E731
    mu_long = u(0.6, 0.9)
    return RosarioParams(
        wheelbase=u(1.58, 1.66),
        wheel_radius=b.wheel_radius * u(1.0, 1.06),
        track=u(1.15, 1.45),
        base_mass=u(90.0, 130.0),
        payload=u(0.0, 30.0),
        com_x=u(0.65, 0.95),
        torque_max=b.torque_max * u(0.8, 1.2),
        p_gain=b.p_gain * u(0.8, 1.2),
        i_gain=b.i_gain * u(0.8, 1.2),
        joint_damping=b.joint_damping * u(0.8, 1.2),
        gearbox_friction=b.gearbox_friction * u(0.8, 1.2),
        rolling_resistance=u(0.05, 0.15),
        # effective rolling radius: Rosario v1 02+04 wheel odometry reads 2-5% below
        # the RTK speed (median ratio 0.95-0.98) with the believed 0.285 m radius
        rpm_jitter=u(0.03, 0.06),
        steer_rate_max=u(15.0, 30.0) * DEG,
        mu_long=mu_long,
        mu_lat=mu_long * u(0.7, 1.0),
        slip_long=u(0.02, 0.10),
        slip_lat=u(0.05, 0.30),
        steer_offset_error=u(-1.0, 1.0) * DEG,
        steer_scale_error=u(-0.05, 0.05),
    )


# ------------------------------------------------------------------------ kinematics
def cmd_to_ackermann(v: float, w: float, wheelbase: float, steer_min: float,
                     steer_max: float, v_eps: float, last_delta: float = 0.0) -> float:
    """Central steering angle for a body-velocity command: tan(delta) = w L / v, which
    gives the right sign in reverse too. Near standstill the wheels are pre-steered as
    if moving at v_eps (in the commanded direction); a pure stop (v = w = 0) holds the
    last angle, as a stepper does."""
    if abs(v) < 1e-9 and abs(w) < 1e-9:
        return last_delta
    v_ref = v if abs(v) >= v_eps else math.copysign(v_eps, v if v != 0.0 else 1.0)
    return float(np.clip(math.atan(w * wheelbase / v_ref), steer_min, steer_max))


def steering_angles(delta: float, wheelbase: float, track: float) -> tuple[float, float]:
    """Ideal Ackermann angles (left, right) for the central (bicycle) angle delta."""
    t = math.tan(delta)
    return (math.atan2(wheelbase * t, wheelbase - track / 2 * t),
            math.atan2(wheelbase * t, wheelbase + track / 2 * t))


def central_angle(left: float, right: float, wheelbase: float, track: float) -> float:
    """Inverse of steering_angles (mean of the two curvatures)."""
    k_l = math.tan(left) / (wheelbase + track / 2 * math.tan(left))
    k_r = math.tan(right) / (wheelbase - track / 2 * math.tan(right))
    return math.atan(wheelbase * (k_l + k_r) / 2)


def wheel_setpoints(v: float, delta: float, wheelbase: float, track: float,
                    radius: float) -> tuple[float, float, float, float]:
    """Wheel angular velocities (FL, FR, RL, RR) [rad/s] rolling without slip about the
    Ackermann instantaneous centre (electronic differential)."""
    w = v * math.tan(delta) / wheelbase
    rl, rr = v - w * track / 2, v + w * track / 2
    sign = 1.0 if v >= 0 else -1.0
    fl = sign * math.hypot(rl, w * wheelbase)
    fr = sign * math.hypot(rr, w * wheelbase)
    return fl / radius, fr / radius, rl / radius, rr / radius


class AckermannCommander:
    """The driver: ramps the speed like a motor controller, turns (v, w) into a central
    steering angle and rate-limits it like the stepper, stops on command timeout."""

    def __init__(self, params: RosarioParams):
        self.p = params
        self.v = 0.0
        self.delta = 0.0
        self.target = (0.0, 0.0)
        self.last_cmd_t = None

    def command(self, t: float, v: float, w: float):
        self.target = (float(v), float(w))
        self.last_cmd_t = t

    def update(self, t: float, dt: float) -> tuple[float, float]:
        p = self.p
        v_t, w_t = self.target
        if self.last_cmd_t is None or t - self.last_cmd_t > p.cmd_timeout:
            v_t = w_t = 0.0
        delta_t = cmd_to_ackermann(v_t, w_t, p.odom_wheelbase, p.steer_min, p.steer_max,
                                   p.v_eps, self.delta)
        step = p.steer_rate_max * dt
        self.delta += float(np.clip(delta_t - self.delta, -step, step))
        self.v += float(np.clip(v_t - self.v, -p.accel_max * dt, p.accel_max * dt))
        return self.v, self.delta


# ------------------------------------------------------------------------ odometry
class HallSpeed:
    """Unsigned wheel speed [rpm] from Hall-sensor edges, as a motor controller
    estimates it: edges counted over a window, or the last edge period at low speed
    (stretched while no new edge arrives), zero after a timeout."""

    def __init__(self, cpr: int, window: float, timeout: float):
        self.cpr, self.window, self.timeout = cpr, window, timeout
        self.count = None
        self.edges = deque()            # (t, n_edges)
        self.last_two = deque(maxlen=2)

    def update(self, t: float, angle: float):
        count = math.floor(angle * self.cpr / (2 * math.pi))
        if self.count is not None and count != self.count:
            self.edges.append((t, abs(count - self.count)))
            self.last_two.append(t)
        self.count = count

    def rpm(self, t: float) -> float:
        while self.edges and self.edges[0][0] <= t - self.window:
            self.edges.popleft()
        if not self.last_two or t - self.last_two[-1] > self.timeout:
            return 0.0
        if len(self.edges) >= 2:
            span = self.edges[-1][0] - self.edges[0][0]
            n = sum(e[1] for e in list(self.edges)[1:])
            if span > 0:
                return 60.0 * n / (self.cpr * span)
        if len(self.last_two) < 2:
            return 0.0
        period = max(self.last_two[1] - self.last_two[0], t - self.last_two[1])
        return 60.0 / (self.cpr * period) if period > 0 else 0.0


class RosarioOdometry:
    """/odom as recorded in the Rosario dataset (see the module docstring)."""

    def __init__(self, params: RosarioParams, seed: int = 0):
        self.p = params
        self.rng = np.random.default_rng([seed, 0x6F646F6D])
        self.hall = [HallSpeed(params.hall_cpr, params.hall_window, params.hall_timeout)
                     for _ in range(2)]
        self.t = None
        self.vel_rpm_prev = 0.0
        self.x = self.y = self.yaw = 0.0
        self.v = self.w = 0.0
        self.bearing = 0
        self.direction = 1

    def set_direction(self, v_cmd: float):
        """Motors direction flag, from the command (kept while stopped)."""
        if v_cmd > 0:
            self.direction = 1
        elif v_cmd < 0:
            self.direction = -1

    def bearing_units(self, delta_true: float) -> int:
        """Steering encoder reading for the true central angle (positive left)."""
        p = self.p
        deg = (delta_true * (1.0 + p.steer_scale_error) + p.steer_offset_error) / DEG
        units = round(-deg / p.steer_units_deg - p.steer_offset_units)
        return int(np.clip(units, -100, 100))

    def believed_delta(self, bearing: int) -> float:
        p = self.p
        return -math.radians((bearing + p.steer_offset_units) * p.steer_units_deg)

    def rpm_reading(self, rpm_left: float, rpm_right: float) -> float:
        """create_bagfile.get_odom: mean of the two rear wheels, outliers dropped."""
        lim = self.p.rpm_outlier
        if rpm_left < lim and rpm_right < lim:
            vel = (rpm_left + rpm_right) / 2.0
        elif min(rpm_left, rpm_right) < lim:
            vel = min(rpm_left, rpm_right)
        else:
            vel = self.vel_rpm_prev
        self.vel_rpm_prev = vel
        return vel

    def update(self, t: float, rear_left: float, rear_right: float,
               delta_true: float) -> bool:
        """Feed rear wheel angles [rad] and the true central steering angle [rad] at
        time t [s]. Returns True when a new 10 Hz sample is in v, w, x, y, yaw."""
        self.hall[0].update(t, rear_left)
        self.hall[1].update(t, rear_right)
        if self.t is None:
            self.t = t
            return False
        if t - self.t < 1.0 / self.p.odom_rate - 1e-9:
            return False
        self.t = t
        p = self.p
        jitter = 1.0 + p.rpm_jitter * float(self.rng.normal()) if p.rpm_jitter > 0 else 1.0
        rpm = self.rpm_reading(*(float(round(h.rpm(t) * jitter)) for h in self.hall))
        self.bearing = self.bearing_units(delta_true)
        delta = self.believed_delta(self.bearing)
        vel = rpm * math.pi * p.odom_wheel_diameter / 60.0 * self.direction
        theta_next = vel / p.odom_wheelbase * math.tan(p.k_factor * delta) * p.odom_dt + self.yaw
        self.v, self.w = vel, (theta_next - self.yaw) / p.odom_dt
        self.x += vel * math.cos(self.yaw) * p.odom_dt
        self.y += vel * math.sin(self.yaw) * p.odom_dt
        self.yaw = theta_next
        return True


# ------------------------------------------------------------------------ SDF
def _box_inertia(m, x, y, z):
    return m / 12 * (y * y + z * z), m / 12 * (x * x + z * z), m / 12 * (x * x + y * y)


def _f(x: float) -> str:
    return f'{x:.6g}'


def _noise(std, bias):
    return (f'<noise type="gaussian"><mean>0</mean><stddev>{_f(std)}</stddev>'
            f'<bias_mean>0</bias_mean><bias_stddev>{_f(bias)}</bias_stddev></noise>')


def rosario_model_sdf(params: RosarioParams, model: str = MODEL) -> str:
    """The robot SDF for the given parameters: base_link at the rear-axle centre (as in
    the dataset), four wheels with torque-limited velocity controllers, two steering
    joints with rate-limited position control, DART tyre-soil contact with WheelSlip
    slip compliance, IMU at the camera, GPS at base_link."""
    p = params
    mass = p.base_mass + p.payload
    ixx, iyy, izz = _box_inertia(mass, p.wheelbase + 0.4, p.track, 0.8)
    r, wd, mw = p.wheel_radius, p.wheel_width, p.wheel_mass
    w_ax = 0.5 * mw * r * r                         # spin inertia (solid disc)
    w_tr = mw * (3 * r * r + wd * wd) / 12
    n_front, n_rear = p.normal_forces()
    chassis_z = 0.9 - r + 0.1                       # panel top ~1.2 m above ground

    def wheel(name, parent, x, y, normal):
        friction = p.gearbox_friction + p.rolling_resistance * normal * r
        steer = parent != 'base_link'
        pose = '0 0 0' if steer else f'{_f(x)} {_f(y)} 0'
        return f'''
    <link name="{name}_wheel">
      <pose relative_to="{parent}">{pose} -1.5708 0 0</pose>
      <inertial>
        <mass>{_f(mw)}</mass>
        <inertia><ixx>{_f(w_tr)}</ixx><iyy>{_f(w_tr)}</iyy><izz>{_f(w_ax)}</izz></inertia>
      </inertial>
      <collision name="collision">
        <geometry><cylinder><radius>{_f(r)}</radius><length>{_f(wd)}</length></cylinder></geometry>
        <surface><friction><ode>
          <mu>{_f(p.mu_lat)}</mu><mu2>{_f(p.mu_long)}</mu2><fdir1>0 0 1</fdir1>
          <slip1>0</slip1><slip2>0</slip2>
        </ode></friction></surface>
      </collision>
      <visual name="visual">
        <geometry><cylinder><radius>{_f(r)}</radius><length>{_f(wd)}</length></cylinder></geometry>
        <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material>
      </visual>
    </link>
    <joint name="{name}_wheel_joint" type="revolute">
      <parent>{parent}</parent>
      <child>{name}_wheel</child>
      <axis><xyz>0 0 1</xyz><dynamics><damping>{_f(p.joint_damping)}</damping><friction>{_f(friction)}</friction></dynamics></axis>
    </joint>'''

    # joint limits: the inner wheel turns further than the central angle
    steer_lo = steering_angles(p.steer_min, p.wheelbase, p.track)[1] - 0.01
    steer_hi = steering_angles(p.steer_max, p.wheelbase, p.track)[0] + 0.01

    def steer_link(name, y):
        return f'''
    <link name="{name}_steer">
      <pose relative_to="base_link">{_f(p.wheelbase)} {_f(y)} 0 0 0 0</pose>
      <inertial>
        <mass>2.0</mass>
        <inertia><ixx>0.02</ixx><iyy>0.02</iyy><izz>0.02</izz></inertia>
      </inertial>
      <visual name="fork">
        <pose>0 0 {_f((chassis_z) / 2)} 0 0 0</pose>
        <geometry><box><size>0.05 0.05 {_f(chassis_z)}</size></box></geometry>
        <material><ambient>0.3 0.3 0.3 1</ambient><diffuse>0.3 0.3 0.3 1</diffuse></material>
      </visual>
    </link>
    <joint name="{name}_steer_joint" type="revolute">
      <parent>base_link</parent>
      <child>{name}_steer</child>
      <axis><xyz>0 0 1</xyz>
        <limit><lower>{_f(steer_lo)}</lower><upper>{_f(steer_hi)}</upper></limit>
      </axis>
    </joint>'''

    wheels = (steer_link('front_left', p.track / 2) + steer_link('front_right', -p.track / 2)
              + wheel('front_left', 'front_left_steer', 0, 0, n_front)
              + wheel('front_right', 'front_right_steer', 0, 0, n_front)
              + wheel('rear_left', 'base_link', 0, p.track / 2, n_rear)
              + wheel('rear_right', 'base_link', 0, -p.track / 2, n_rear))
    drives = ''.join(f'''
    <plugin filename="gz-sim-joint-controller-system" name="gz::sim::systems::JointController">
      <joint_name>{j}</joint_name>
      <topic>/model/{model}/joint/{j}/cmd_vel</topic>
      <use_force_commands>true</use_force_commands>
      <p_gain>{_f(p.p_gain)}</p_gain>
      <i_gain>{_f(p.i_gain)}</i_gain>
      <d_gain>0</d_gain>
      <i_max>{_f(p.torque_max)}</i_max>
      <i_min>{_f(-p.torque_max)}</i_min>
      <cmd_max>{_f(p.torque_max)}</cmd_max>
      <cmd_min>{_f(-p.torque_max)}</cmd_min>
    </plugin>''' for j in WHEEL_JOINTS)
    # ABS mode (use_velocity_commands): the joint moves to the set-point at up to
    # cmd_max rad/s whatever the load, like a stepper that does not lose steps.
    steers = ''.join(f'''
    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">
      <joint_name>{j}</joint_name>
      <topic>/model/{model}/joint/{j}/cmd_pos</topic>
      <use_velocity_commands>true</use_velocity_commands>
      <cmd_max>{_f(p.steer_rate_max)}</cmd_max>
      <cmd_min>{_f(-p.steer_rate_max)}</cmd_min>
    </plugin>''' for j in STEER_JOINTS)
    slip = ''.join(f'''
      <wheel link_name="{w}_wheel">
        <slip_compliance_lateral>{_f(p.slip_lat)}</slip_compliance_lateral>
        <slip_compliance_longitudinal>{_f(p.slip_long)}</slip_compliance_longitudinal>
        <wheel_normal_force>{_f(n_front if w.startswith('front') else n_rear)}</wheel_normal_force>
        <wheel_radius>{_f(r)}</wheel_radius>
      </wheel>''' for w in WHEELS)
    gyro = _noise(p.gyro_noise, p.gyro_bias)
    acc = _noise(p.accel_noise, p.accel_bias)
    return f'''<?xml version="1.0" ?>
<!-- Generated by mamba_ekf_sim.rosario_base.rosario_model_sdf: do not edit by hand. -->
<sdf version="1.9">
  <model name="{model}">
    <pose>0 0 1.0 0 0 0</pose>

    <link name="base_link">
      <inertial>
        <pose>{_f(p.com_x)} 0 {_f(p.com_z)} 0 0 0</pose>
        <mass>{_f(mass)}</mass>
        <inertia><ixx>{_f(ixx)}</ixx><iyy>{_f(iyy)}</iyy><izz>{_f(izz)}</izz></inertia>
      </inertial>
      <collision name="chassis_collision">
        <pose>{_f(p.wheelbase / 2)} 0 {_f(chassis_z)} 0 0 0</pose>
        <geometry><box><size>{_f(p.wheelbase + 0.4)} {_f(p.track - wd - 0.05)} 0.2</size></box></geometry>
      </collision>
      <visual name="panel">
        <pose>{_f(p.wheelbase / 2)} 0 {_f(chassis_z + 0.12)} 0 0 0</pose>
        <geometry><box><size>{_f(p.wheelbase + 0.4)} {_f(p.track + 0.1)} 0.04</size></box></geometry>
        <material><ambient>0.1 0.15 0.4 1</ambient><diffuse>0.1 0.15 0.4 1</diffuse></material>
      </visual>
      <visual name="frame">
        <pose>{_f(p.wheelbase / 2)} 0 {_f(chassis_z)} 0 0 0</pose>
        <geometry><box><size>{_f(p.wheelbase + 0.2)} {_f(p.track - wd - 0.05)} 0.2</size></box></geometry>
        <material><ambient>0.7 0.7 0.7 1</ambient><diffuse>0.7 0.7 0.7 1</diffuse></material>
      </visual>

      <sensor name="imu_sensor" type="imu">
        <pose>{_f(p.imu_x)} {_f(p.imu_y)} {_f(p.imu_z)} 0 0 0</pose>
        <always_on>1</always_on>
        <update_rate>{_f(p.imu_rate)}</update_rate>
        <topic>/imu</topic>
        <imu>
          <angular_velocity><x>{gyro}</x><y>{gyro}</y><z>{gyro}</z></angular_velocity>
          <linear_acceleration><x>{acc}</x><y>{acc}</y><z>{acc}</z></linear_acceleration>
        </imu>
      </sensor>

      <sensor name="gps_sensor" type="navsat">
        <always_on>1</always_on>
        <update_rate>{_f(p.gps_rate)}</update_rate>
        <topic>/gps/fix</topic>
        <navsat>
          <position_sensing>
            <horizontal><noise type="gaussian"><mean>0</mean><stddev>{_f(p.gps_std_deg)}</stddev></noise></horizontal>
            <vertical><noise type="gaussian"><mean>0</mean><stddev>2.0</stddev></noise></vertical>
          </position_sensing>
        </navsat>
      </sensor>
    </link>
{wheels}
{drives}
{steers}
    <plugin filename="gz-sim-wheel-slip-system" name="gz::sim::systems::WheelSlip">{slip}
    </plugin>
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
      <topic>/joint_states</topic>
    </plugin>
  </model>
</sdf>
'''
