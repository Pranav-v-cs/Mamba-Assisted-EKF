"""Conversion of GPS fixes to a local East-North frame."""

import numpy as np

EARTH_RADIUS = 6378137.0  # WGS-84 equatorial radius [m]


class LocalENU:
    """Equirectangular projection around the first fix.

    Accurate to well under a centimetre over a few kilometres, which is plenty
    for a ground robot; swap for a proper geodetic library if ranges grow.
    """

    def __init__(self):
        self.origin = None

    def set_origin(self, lat_deg: float, lon_deg: float) -> None:
        """Fix the origin (e.g. the simulator's datum) instead of using the first fix."""
        self.origin = (np.radians(lat_deg), np.radians(lon_deg))

    def to_local(self, lat_deg: float, lon_deg: float) -> tuple[float, float]:
        lat, lon = np.radians(lat_deg), np.radians(lon_deg)
        if self.origin is None:
            self.origin = (lat, lon)
        lat0, lon0 = self.origin
        east = (lon - lon0) * np.cos(lat0) * EARTH_RADIUS
        north = (lat - lat0) * EARTH_RADIUS
        return float(east), float(north)
