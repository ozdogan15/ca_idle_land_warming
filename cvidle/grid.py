"""The 990 m grid: crop and idle shares, satellite surface temperature, greenness, ET."""

import numpy as np

from .paths import DATA

SHAPE = (877, 545)
CELL_KM = 0.99


class Grid:
    """Full-size arrays (year x row x column), rebuilt from the cells that hold cropland."""

    def __init__(self):
        z = np.load(DATA / "grid_1km.npz")
        self.years = z["years"]
        self.lat, self.lon = z["lat"], z["lon"]
        self.cell = z["cell"]
        # stored as the number of 30 m pixels out of 33 x 33
        self.crop = self.expand(z["crop_pixels"] / 1089.0, 0.0)
        self.idle = self.expand(z["idle_pixels"] / 1089.0, 0.0)
        for k in ("day", "night", "ndvi", "et"):
            setattr(self, k, self.expand(z[k], np.nan))
        self.share = self.idle / np.maximum(self.crop, 1e-6)

    def expand(self, a, fill):
        out = np.full(a.shape[:-1] + (SHAPE[0] * SHAPE[1],), fill, a.dtype)
        out[..., self.cell] = a
        return out.reshape(a.shape[:-1] + SHAPE)

    def monthly(self):
        """Monthly ET (April-October, mm) and April NDVI."""
        z = np.load(DATA / "monthly_1km.npz")
        return self.expand(z["et"], np.nan), self.expand(z["ndvi_april"], np.nan)

    def switching(self):
        """Cells mostly cropped in at least 2 summers and mostly idle in at least 2."""
        f = self.share
        return (self.crop.min(0) > 0.8) & ((f > 0.8).sum(0) >= 2) & ((f < 0.2).sum(0) >= 2)

    def km_from(self, lat, lon):
        return 111.2 * np.hypot(self.lat - lat, (self.lon - lon) * np.cos(np.radians(lat)))


def disk(radius_km):
    n = int(np.ceil(radius_km / CELL_KM))
    g = np.arange(-n, n + 1) * CELL_KM
    return (np.hypot(g[:, None], g[None]) <= radius_km).astype(float)
