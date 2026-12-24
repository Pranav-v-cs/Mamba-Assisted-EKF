"""Planar error-state EKF fusing IMU, wheel odometry and GPS.

Nominal state x = [px, py, yaw, v, b_g, b_a]
    px, py : position in the local ENU frame [m]
    yaw    : heading [rad]
    v      : forward speed in the body frame [m/s]
    b_g    : gyro z bias [rad/s]
    b_a    : accelerometer x bias [m/s^2]

The IMU (gyro z, accel x) drives the prediction step. Wheel odometry observes
forward speed and yaw rate (the latter makes the gyro bias observable), and
GPS observes position. Each noise covariance can be scaled at runtime, which
is how the Mamba mismatch detector adapts the filter.

The error state has the same layout as the nominal state. For this planar
model the error composes additively, so injection is a plain addition (with
yaw wrapping) and the covariance reset Jacobian is the identity.
"""

import math
from dataclasses import dataclass

import numpy as np

PX, PY, YAW, V, BG, BA = range(6)
N_STATE = 6
_EYE = np.eye(N_STATE)
_TWO_PI = 2.0 * math.pi


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _inv2(M: np.ndarray) -> np.ndarray:
    """Inverse of a 2x2 matrix (closed form; ~20x faster than np.linalg.inv here)."""
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    det = a * d - b * c
    if det == 0.0:
        raise np.linalg.LinAlgError('singular 2x2 innovation covariance')
    return np.array([[d, -b], [-c, a]]) / det


@dataclass
class NoiseParams:
    gyro_noise: float = 0.01          # rad/s/sqrt(Hz)
    accel_noise: float = 0.1          # m/s^2/sqrt(Hz)
    gyro_bias_walk: float = 1e-4      # rad/s^2/sqrt(Hz)
    accel_bias_walk: float = 1e-3     # m/s^3/sqrt(Hz)
    wheel_v_std: float = 0.05         # m/s
    wheel_w_std: float = 0.05         # rad/s
    # Relative (scale-factor) error of wheel odometry: encoder radius and track-width
    # calibration, skid in turns. Added in quadrature, so the wheel yaw rate is trusted
    # less in sharp turns instead of turning its scale error into a gyro-bias estimate.
    wheel_v_scale_std: float = 0.0    # fraction of |v|
    wheel_w_scale_std: float = 0.0    # fraction of |w|
    gyro_bias_init_std: float = 0.05  # rad/s, initial gyro-bias uncertainty
    gps_std: float = 1.0              # m, used when the fix carries no covariance


@dataclass
class UpdateResult:
    accepted: bool
    nis: float                        # normalised innovation squared (nominal R)
    innovation: np.ndarray            # y = z - h(x)
    S: np.ndarray                     # innovation covariance H P H^T + R
    R: np.ndarray                     # measurement covariance actually used
    R_nominal: np.ndarray             # measurement covariance before any scaling


class PlanarESEKF:

    def __init__(self, noise: NoiseParams | None = None,
                 initial_std=None):
        self.noise = noise or NoiseParams()
        self.x = np.zeros(N_STATE)
        if initial_std is None:
            initial_std = (10.0, 10.0, np.pi, 1.0, self.noise.gyro_bias_init_std, 0.5)
        self.P = np.diag(np.square(initial_std))
        self.last_gyro = 0.0          # latest raw gyro z, used by the wheel yaw-rate model
        self._F = np.eye(N_STATE)    # state transition, reused by predict()
        self.q_scale = 1.0
        self.r_wheel_scale = 1.0
        self.r_gps_scale = 1.0
        # Full measurement covariances estimated online (Sage-Husa / IAE); when set they
        # replace the nominal R of that sensor (the scale factors still apply on top).
        self.R_override = {'wheel': None, 'gps': None}

    # ------------------------------------------------------------------ predict
    def predict(self, gyro_z: float, accel_x: float, dt: float) -> None:
        if dt <= 0.0:
            return
        self.last_gyro = gyro_z
        x = self.x
        px, py, yaw, v, bg, ba = x.tolist()
        c, s = math.cos(yaw), math.sin(yaw)

        x[PX] = px + v * c * dt
        x[PY] = py + v * s * dt
        x[YAW] = (yaw + (gyro_z - bg) * dt + math.pi) % _TWO_PI - math.pi
        x[V] = v + (accel_x - ba) * dt

        # F P F^T with a preallocated F (only its six motion entries change) and the
        # diagonal Q added in place: ~2x faster than building F and Q every call.
        F = self._F
        F[PX, YAW] = -v * s * dt
        F[PX, V] = c * dt
        F[PY, YAW] = v * c * dt
        F[PY, V] = s * dt
        F[YAW, BG] = -dt
        F[V, BA] = -dt
        P = F @ self.P @ F.T
        n, q = self.noise, self.q_scale * dt
        P[YAW, YAW] += q * n.gyro_noise ** 2
        P[V, V] += q * n.accel_noise ** 2
        P[BG, BG] += q * n.gyro_bias_walk ** 2
        P[BA, BA] += q * n.accel_bias_walk ** 2
        self.P = P

    # ------------------------------------------------------------------ updates
    def update_wheel(self, v_meas: float, w_meas: float,
                     inflate_above: float = 0.0) -> UpdateResult:
        # Wheel yaw rate equals the true rate, i.e. gyro reading minus bias.
        z = np.array([v_meas, w_meas])
        h = np.array([self.x[V], self.last_gyro - self.x[BG]])
        H = np.zeros((2, N_STATE))
        H[0, V] = 1.0
        H[1, BG] = -1.0
        n = self.noise
        R = np.array([[n.wheel_v_std ** 2 + (n.wheel_v_scale_std * v_meas) ** 2, 0.0],
                      [0.0, n.wheel_w_std ** 2 + (n.wheel_w_scale_std * w_meas) ** 2]])
        return self._update(z - h, H, R, self.r_wheel_scale, inflate_above=inflate_above,
                            R_base=self.R_override['wheel'])

    def update_gps(self, east: float, north: float, cov: np.ndarray | None = None,
                   gate: float = 0.0, inflate_above: float = 0.0) -> UpdateResult:
        z = np.array([east, north])
        H = np.zeros((2, N_STATE))
        H[0, PX] = 1.0
        H[1, PY] = 1.0
        R = cov if cov is not None else np.eye(2) * self.noise.gps_std ** 2
        return self._update(z - self.x[[PX, PY]], H, R, self.r_gps_scale, gate, inflate_above,
                            R_base=self.R_override['gps'])

    def _update(self, y, H, R_nominal, scale=1.0, gate: float = 0.0,
                inflate_above: float = 0.0, R_base=None) -> UpdateResult:
        """``gate``: reject if the NIS under the scaled R exceeds it. ``inflate_above``:
        robust update that inflates R by NIS / inflate_above above it (0 disables).

        The reported ``nis`` uses the nominal R, so adaptation schemes that consume it
        do not see their own scaling fed back.
        """
        PHt = self.P @ H.T
        HPH = H @ PHt
        nis = float(y @ _inv2(HPH + R_nominal) @ y)
        R = scale * (R_nominal if R_base is None else R_base)
        S = HPH + R
        S_inv = _inv2(S)
        nis_scaled = float(y @ S_inv @ y)
        if gate > 0.0 and nis_scaled > gate:
            return UpdateResult(False, nis, y, S, R, R_nominal)
        if inflate_above > 0.0 and nis_scaled > inflate_above:
            R = R * (nis_scaled / inflate_above)
            S = HPH + R
            S_inv = _inv2(S)

        K = PHt @ S_inv
        dx = K @ y
        I_KH = _EYE - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # Joseph form

        self._inject(dx)
        return UpdateResult(True, nis, y, S, R, R_nominal)

    def _inject(self, dx: np.ndarray) -> None:
        self.x += dx
        self.x[YAW] = wrap_angle(self.x[YAW])
        # Reset Jacobian is identity for this additive error parameterisation.
