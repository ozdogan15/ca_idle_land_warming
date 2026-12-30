"""Each station against its own baseline: its five summers with the least idle land."""

import numpy as np
import pandas as pd

from .model import idle_table, temperature
from .paths import DATA

Y = np.arange(2008, 2025)
_covariates = pd.read_csv(DATA / "station_covariates.csv")


class Panel:
    """Station x year arrays: temperature T, idle share X, reanalysis E, region (1 = north)."""

    def __init__(self, v="tmax", radius=15, net=None):
        P = temperature[temperature.year.isin(Y)]
        J = idle_table[(idle_table.radius == radius) & (idle_table.cropshare > 0.2)]
        T = P.pivot_table(index="id", columns="year", values=v).reindex(columns=Y)
        T = T[T.notna().sum(axis=1) >= 8]
        X = J.pivot(index="id", columns="year", values="idle").reindex(columns=Y)
        ids = T.index.intersection(X.index)
        if net:
            ids = ids[ids.str.startswith("CIMIS") == (net == "cimis")]
        self.ids, self.T, self.X = ids, T.loc[ids].values, X.loc[ids].values
        E = _covariates.pivot_table(index="id", columns="year", values="era_" + v)
        self.E = E.reindex(index=ids, columns=Y).values
        self.region = (P.groupby("id").lat.last()[ids].values > 38).astype(int)
        self.cimis = np.array([i.startswith("CIMIS") for i in ids])

    def shuffle(self, rng):
        """Order that swaps stations within region and network."""
        p, g = np.arange(len(self.ids)), self.region * 2 + self.cimis
        for k in np.unique(g):
            p[g == k] = rng.permutation(p[g == k])
        return p


def above_baseline(X, T, summers=5):
    """Idle share minus the station's baseline, and which summers form the baseline."""
    x = np.where(np.isfinite(T), X, np.nan)
    s = np.sort(x, 1)[:, :summers]
    b = np.isfinite(x) & (x <= s[:, -1:])
    return x - np.nanmean(np.where(b, x, np.nan), 1)[:, None], b


def temperature_change(p, D, b, weather="B"):
    """Temperature minus the station's baseline temperature.

    weather A: nothing removed. B: minus the regional series from stations that were within
    5 points of their own baseline that year. C: minus ERA5-Land at the station.
    """
    T = p.T
    if weather == "C":
        T = T - p.E
    if weather == "B":
        low = np.isfinite(T) & (D < 0.05)
        W, m = np.zeros((2, T.shape[1])), np.nanmean(T, 1)
        for _ in range(40):
            for r in (0, 1):
                W[r] = np.nanmean(np.where(low & (p.region == r)[:, None], T - m[:, None], np.nan), 0)
            m = np.nanmean(np.where(low, T - W[p.region], np.nan), 1)
        T = T - W[p.region]
    return T - np.nanmean(np.where(b, T, np.nan), 1)[:, None]


def idled_mean(A, D, least=0.10):
    """Mean change per station over summers at least `least` above the baseline."""
    e = np.nanmean(np.where(D >= least, A, np.nan), 1)
    return e[np.isfinite(e)]


def spells(A, D):
    """Before, during and after idled spells (>=10 points) bounded by summers below 5 points."""
    out = []
    for i in range(len(D)):
        j, s = 0, []
        while j < 17:
            if D[i, j] >= 0.1:
                k = j
                while k + 1 < 17 and not D[i, k + 1] < 0.05:
                    k += 1
                before = [t for t in range(max(0, j - 2), j) if D[i, t] < 0.05]
                after = [t for t in range(k + 1, min(17, k + 3)) if D[i, t] < 0.05]
                during = [t for t in range(j, k + 1) if D[i, t] >= 0.1]
                if before and after:
                    s.append([np.nanmean(A[i, z]) for z in (before, during, after)])
                j = k + 1
            else:
                j += 1
        if s:
            out.append(np.nanmean(s, 0))
    return np.array(out)


def spell_effect(s):
    return s[:, 1] - (s[:, 0] + s[:, 2]) / 2


def interval(e, rng, draws=2000):
    """95% interval from resampling stations."""
    m = [e[rng.integers(0, len(e), len(e))].mean() for _ in range(draws)]
    return np.percentile(m, [2.5, 97.5])
