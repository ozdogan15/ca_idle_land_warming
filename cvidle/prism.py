"""PRISM June-August temperature on 9 km cells of Valley farmland."""

import numpy as np
import pandas as pd

from .paths import DATA


def block_mean(a, h, w, k=9):
    return a[..., : h * k, : w * k].reshape(a.shape[:-2] + (h, k, w, k)).mean((-3, -1))


class Cells:
    """Cells on the Valley floor below 500 m with more than 20% cropland within 15 km."""

    def __init__(self, grid):
        g = np.load(DATA / "prism_9km.npz")
        self.years = grid.years
        h, w = g["z"].shape
        la, lo = block_mean(grid.lat, h, w), block_mean(grid.lon, h, w)
        keep = []
        for i, j in zip(*np.where((g["cv"] > 0.5) & (g["z"] < 500) & np.isfinite(g["tmax"]).all(0))):
            k = grid.km_from(la[i, j], lo[i, j]) <= 15
            if grid.crop[:, k].sum(1).mean() / k.sum() > 0.2:
                keep.append((i, j))
        i, j = np.array(keep).T
        self.lat, self.lon, self.tmax = la[i, j], lo[i, j], g["tmax"][:, i, j].T
        self.block = np.floor(self.lat / 0.5) * 1000 + np.floor(self.lon / 0.5)  # ~50 km blocks
        self.x = {}

    def fit(self, xs, use=None, years=(2008, 2024)):
        """Cell and region-year effects; errors clustered by block."""
        t = (self.years >= years[0]) & (self.years <= years[1])
        q = np.ones(self.lat.size, bool) if use is None else use.copy()
        q &= np.all([np.isfinite(self.x[k][:, t]).all(1) for k in xs], 0)
        A = [a[q][:, t].copy() for a in [self.tmax] + [self.x[k] for k in xs]]
        north = self.lat[q] > 38
        for a in A:
            a -= a.mean(1, keepdims=True)
            for u in (north, ~north):
                if u.any():
                    a[u] -= a[u].mean(0)
        y, B = A[0], np.stack(A[1:])
        XX = np.linalg.inv(np.einsum("ict,jct->ij", B, B))
        b = XX @ np.einsum("ict,ct->i", B, y)
        e = y - np.einsum("i,ict->ct", b, B)
        Q = pd.DataFrame(np.einsum("ict,ct->ic", B, e).T).groupby(self.block[q]).sum().values
        n = len(Q)
        return b, np.sqrt(np.diag(XX @ Q.T @ Q @ XX) * n / (n - 1)), q.sum()
