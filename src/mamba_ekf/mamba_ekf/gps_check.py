"""GPS cross-check: which sensor is wrong when GPS and the robot's own motion disagree?

The model of a GPS task (mamba_ekf.features) predicts, from the IMU, the wheels and
the commands if there are any, how far GPS should say the robot moved over two
baselines. The two residuals separate the faults without training on any:

    gps_step   (2 s)  a GPS fault is a jump or scatter of metres within one fix, while a
                      wheel fault builds up slowly and hardly shows over 2 s
                      -> GPS is suspect: inflate its noise
    gps_track  (4 s)  a disagreement that no GPS jump explains -> the wheels are wrong:
                      inflate theirs

A constant GPS offset is visible only when it appears and disappears, so the verdict on
GPS is held until the filter, which is dead reckoning meanwhile, agrees with GPS again
or ``hold`` seconds have passed (dead reckoning drifts, so the filter cannot overrule
GPS for ever).

Torch-free: evaluation workers import this.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mamba_ekf.features import GPS_BASELINES

AGREE_CHI2 = 5.991             # 95% chi-square, 2 dof: a fix consistent with the filter


@dataclass
class GpsCheckParams:
    threshold: float = 12.0    # squared normalised gps_step residual that means a GPS fault
    gain: float = 1.0          # GPS noise scale per unit of excess
    max_scale: float = 100.0
    hold: float = 30.0         # s a verdict on GPS outlives the last detected jump
    agree_fixes: int = 3       # consecutive fixes that must agree with the filter
    track_threshold: float = 3.0   # smoothed squared gps_track residual that blames the wheels
    track_gain: float = 1.0
    track_tau: float = 3.0     # s, smoothing of the gps_track residual


class GpsCheck:

    def __init__(self, params: GpsCheckParams | None = None):
        self.params = params or GpsCheckParams()
        self.gps_scale = 1.0
        self.wheel_scale = 1.0
        self.score = 1.0           # like MismatchDetector's: ~1 when nothing is wrong
        self.suspect = False
        self._track = 1.0
        self._last_jump = -math.inf
        self._last_t = None
        self._agreed = 0

    def on_fix(self, t: float, z_step: float, z_track: float, nis: float | None) -> None:
        """One new GPS fix: normalised residuals (NaN if unavailable, e.g. after an
        outage) and the filter's NIS for the fix under the nominal GPS noise."""
        p = self.params
        step2 = z_step * z_step
        jump = step2 > p.threshold                        # False for NaN
        if jump:
            scale = min(1.0 + p.gain * (step2 - p.threshold), p.max_scale)
            self.gps_scale = max(scale, self.gps_scale)
            self.suspect, self._last_jump, self._agreed = True, t, 0
        elif self.suspect:
            agrees = nis is not None and nis < AGREE_CHI2
            self._agreed = self._agreed + 1 if agrees else 0
            clear = t - self._last_jump >= GPS_BASELINES['gps_step']
            if ((clear and self._agreed >= p.agree_fixes)
                    or t - self._last_jump > p.hold):
                self.suspect, self.gps_scale = False, 1.0

        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        # gps_track also contains the jump until its baseline has passed it
        usable = (not self.suspect and math.isfinite(z_track)
                  and t - self._last_jump > GPS_BASELINES['gps_track'] + 1.0)
        target = z_track * z_track if usable else 1.0      # no evidence: relax to nominal
        a = 1.0 - math.exp(-dt / p.track_tau)
        self._track += a * (target - self._track)
        self.wheel_scale = min(
            1.0 + p.track_gain * max(0.0, self._track - p.track_threshold), p.max_scale)
        self.score = max(self._track, self.gps_scale if self.suspect else 1.0)
