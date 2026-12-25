"""Sensor handling around PlanarESEKF, shared by esekf_node and offline replay."""

from dataclasses import dataclass

import numpy as np

from mamba_ekf.esekf import PX, PY, YAW, NoiseParams, PlanarESEKF, UpdateResult
from mamba_ekf.geo import LocalENU

GPS_STATUS_NO_FIX = -1   # sensor_msgs/NavSatStatus.STATUS_NO_FIX


@dataclass
class LocalizerParams:
    gps_gate: float = 13.8            # chi2(2) 99.9%; <= 0 disables gating
    gps_max_rejections: int = 5       # accept ungated after this many consecutive rejects,
                                      # so an overconfident filter cannot lock GPS out
    gps_relock: bool = False          # after that many rejects, if the rejected fixes agree
                                      # with each other, widen the position and heading
                                      # covariance to match the error (see _relock). Off here
                                      # and on in localization.yaml, so that definition
                                      # hashes differ from results computed without it
    use_gps_covariance: bool = True
    wheel_robust_chi2: float = 0.0    # robust R inflation above this NIS; 0 disables
    gps_robust_chi2: float = 0.0


def chi2_quantile_99(dof: int) -> float:
    """99% chi-square quantile (Wilson-Hilferty; within 1% for dof >= 2)."""
    a = 2.0 / (9.0 * dof)
    return dof * (1.0 - a + 2.3263479 * a ** 0.5) ** 3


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
        self.gps_relocks = 0
        # Set by a detector that has evidence, independent of this filter's innovations,
        # that GPS itself is faulty: no re-lock onto it meanwhile.
        self.gps_suspect = False
        self._rejected = []           # (t, innovation) of the current run of rejects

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
            if self.params.gps_relock and not self.gps_suspect:
                self._relock(east, north, cov)
        result = self.ekf.update_gps(east, north, cov, gate, self.params.gps_robust_chi2)
        if result.accepted:
            self.gps_consecutive_rejects = 0
            self._rejected.clear()
        else:
            self._rejected.append((self.last_imu_time, result.innovation))
            self.gps_rejected += 1
            self.gps_consecutive_rejects += 1
        return result

    def _relock(self, east: float, north: float, cov: np.ndarray | None) -> bool:
        """Recover from an overconfident filter that keeps rejecting GPS.

        Accepting one ungated fix corrects the position but hardly the heading, whose
        variance is far too small, so the filter drifts off and locks out again. If the
        rejected fixes and this one lie on a smooth track relative to the filter (a line
        in time fits their innovations to within the GPS noise), the filter has drifted:
        scale the position and heading covariance so that this fix has its expected NIS
        (2). Scattered fixes mean noisy GPS, and the covariance is left alone. A constant
        GPS offset looks exactly like filter drift and is followed.
        """
        ekf = self.ekf
        R = ekf.R_override['gps']
        if R is None:
            R = cov if cov is not None else np.eye(2) * ekf.noise.gps_std ** 2
        R = R * ekf.r_gps_scale
        innovation = np.array([east, north]) - ekf.x[[PX, PY]]
        track = [*self._rejected, (self.last_imu_time, innovation)]
        dof = 2 * len(track) - 4                           # two lines: 4 parameters
        if dof <= 0:
            return False
        t = np.array([s[0] for s in track])
        A = np.column_stack([np.ones(len(t)), t - t[0]])
        Y = np.array([s[1] for s in track])
        r = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
        if np.einsum('ij,jk,ik->', r, np.linalg.inv(R), r) > chi2_quantile_99(dof):
            return False
        S = ekf.P[:2, :2] + R
        factor = float(innovation @ np.linalg.solve(S, innovation)) / 2.0
        if factor <= 1.0:
            return False
        scale = np.ones(len(ekf.x))
        scale[[PX, PY]] = np.sqrt(factor)
        # heading: at most "unknown" (std pi)
        scale[YAW] = min(np.sqrt(factor), max(1.0, np.pi / np.sqrt(ekf.P[YAW, YAW])))
        ekf.P = ekf.P * np.outer(scale, scale)
        self.gps_relocks += 1
        return True

    def set_scales(self, q_scale=1.0, r_wheel_scale=1.0, r_gps_scale=1.0) -> None:
        self.ekf.q_scale = q_scale
        self.ekf.r_wheel_scale = r_wheel_scale
        self.ekf.r_gps_scale = r_gps_scale
