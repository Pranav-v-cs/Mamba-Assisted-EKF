"""Sensor handling around PlanarESEKF, shared by esekf_node and offline replay."""

from dataclasses import dataclass

import numpy as np

from mamba_ekf.esekf import NoiseParams, PlanarESEKF, UpdateResult
from mamba_ekf.geo import LocalENU

GPS_STATUS_NO_FIX = -1   # sensor_msgs/NavSatStatus.STATUS_NO_FIX


@dataclass
class LocalizerParams:
    gps_gate: float = 13.8            # chi2(2) 99.9%; <= 0 disables gating
    gps_max_rejections: int = 5       # accept ungated after this many consecutive rejects,
                                      # so an overconfident filter cannot lock GPS out
    use_gps_covariance: bool = True
    wheel_robust_chi2: float = 0.0    # robust R inflation above this NIS; 0 disables
    gps_robust_chi2: float = 0.0


class Localizer:
    """Time bookkeeping, GPS projection and noise scaling for the ESEKF."""

    def __init__(self, noise: NoiseParams | None = None,
                 params: LocalizerParams | None = None):
        self.ekf = PlanarESEKF(noise)
        self.enu = LocalENU()
        self.params = params or LocalizerParams()
        self.last_imu_time = None
        self.gps_rejected = 0
        self.gps_consecutive_rejects = 0

    @property
    def initialised(self) -> bool:
        return self.last_imu_time is not None

    def on_imu(self, t: float, gyro_z: float, accel_x: float) -> None:
        if self.last_imu_time is not None:
            self.ekf.predict(gyro_z, accel_x, t - self.last_imu_time)
        else:
            self.ekf.last_gyro = gyro_z
        self.last_imu_time = t

    def on_wheel(self, v: float, w: float) -> UpdateResult | None:
        if not self.initialised:
            return None
        return self.ekf.update_wheel(v, w, self.params.wheel_robust_chi2)

    def on_gps(self, lat: float, lon: float, cov: np.ndarray | None = None,
               status: int = 0) -> UpdateResult | None:
        """``cov`` is the 2x2 east/north covariance, or None if unknown.
        Returns None when the fix is unusable (no fix / not initialised)."""
        if not self.initialised or status <= GPS_STATUS_NO_FIX:
            return None
        east, north = self.enu.to_local(lat, lon)
        if not self.params.use_gps_covariance:
            cov = None
        elif cov is not None and not (np.all(np.isfinite(cov)) and np.trace(cov) > 0.0):
            cov = None                   # a reported-but-empty covariance (some drivers)
        gate = self.params.gps_gate
        if self.gps_consecutive_rejects >= self.params.gps_max_rejections:
            gate = 0.0
        result = self.ekf.update_gps(east, north, cov, gate, self.params.gps_robust_chi2)
        if result.accepted:
            self.gps_consecutive_rejects = 0
        else:
            self.gps_rejected += 1
            self.gps_consecutive_rejects += 1
        return result

    def set_scales(self, q_scale=1.0, r_wheel_scale=1.0, r_gps_scale=1.0) -> None:
        self.ekf.q_scale = q_scale
        self.ekf.r_wheel_scale = r_wheel_scale
        self.ekf.r_gps_scale = r_gps_scale
