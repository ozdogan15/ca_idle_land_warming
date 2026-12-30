"""The station model of the paper.

T(i,y) = b * F(i,y) + station intercept + (region x network x year) intercept + error

T is June-August mean daily maximum or minimum temperature, F the share of irrigated
land within a radius that was idle. Region is north or south of 38 N. The standard error
is the larger of (a) clustered by station and (b) Conley: all years within a station plus
stations within 75 km in the same year, with linearly declining weights.
"""

import numpy as np
import pandas as pd

from .paths import DATA

CI = 1.99  # multiplier for 95% intervals

temperature = pd.read_csv(DATA / "station_summer_temperature.csv")
temperature["net"] = np.where(temperature.id.str.startswith("CIMIS"), "cimis", "noaa")
temperature["g"] = temperature.net + (temperature.lat > 38).astype(int).astype(str)
idle_table = pd.read_csv(DATA / "idle_share_by_station.csv")


def build(v="tmax", radius=15, x="idle", net=None, years=(2008, 2024)):
    """Station-summers with temperature `v` and idle share `x`; >20% cropland in the circle."""
    share = idle_table[(idle_table.radius == radius) & (idle_table.cropshare > 0.2)]
    d = temperature.merge(share, on=["id", "year"]).dropna(subset=[v, x])
    d = d[d.year.between(*years)]
    if net:
        d = d[d.net == net]
    d = d[d.groupby(["g", "year"]).id.transform("count") > 1]
    return d[d.groupby("id").year.transform("count") > 1].reset_index(drop=True)


def prune(d, passes=4):
    """Drop groups with one station and stations with one year (they carry no information)."""
    for _ in range(passes):
        d = d[d.groupby("id").year.transform("count") > 1]
        d = d[d.groupby(["g", "year"]).id.transform("count") > 1]
    return d.reset_index(drop=True)


def shifted(years, source=None, name="next", x="idle", radius=15):
    """Idle share `years` later, stored under the current year (placebo tests)."""
    if source is None:
        source = idle_table[idle_table.radius == radius][["id", "year", x]]
    s = source[["id", "year", x]].copy()
    s["year"] -= years
    return s.rename(columns={x: name})


def design(d, trend=False, gradients=False, unit="id"):
    """Dummy variables: one per station (or record piece) and one per region-network-year."""
    X = [pd.get_dummies(d[unit]).values, pd.get_dummies(d.g + d.year.astype(str)).values]
    if trend:
        X.append(pd.get_dummies(d[unit]).values * (d.year.values - 2016)[:, None] / 8)
    if gradients:
        yr = pd.get_dummies(d.year).values
        X += [yr * (d.lat.values - 37.0)[:, None], yr * (d.lon.values + 120.5)[:, None]]
    return np.hstack(X).astype(float)


def basis(X):
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, s > 1e-9 * s[0]]


def distance_km(d):
    la, lo = np.radians(d.lat.values), np.radians(d.lon.values)
    return 6371 * np.hypot(la[:, None] - la, (lo[:, None] - lo) * np.cos(np.radians(37)))


def conley_weights(d, km=75):
    same = d.id.values[:, None] == d.id.values
    year = d.year.values[:, None] == d.year.values
    near = np.clip(1 - distance_km(d) / km, 0, None)
    return same.astype(float), np.where(same, 1.0, np.where(year, near, 0))


class Fit:
    """Slopes `b`, standard errors `se`, sample sizes and residual quantities."""

    def __init__(self, **k):
        self.__dict__.update(k)

    def ci(self, i=0):
        return self.b[i] - CI * self.se[i], self.b[i] + CI * self.se[i]

    def text(self, i=0):
        return f"{self.b[i]:6.2f} +- {self.se[i]:.2f}"


def fit(d, v="tmax", xs="idle", se=True, extra=None, **k):
    """Regress `v` on the variables `xs` with the paper's fixed effects.

    A column `sid` (record piece) replaces `id` for the intercepts if present; errors
    stay clustered by station. `extra` adds columns to the fixed effects.
    """
    xs = [xs] if isinstance(xs, str) else list(xs)
    d = d.dropna(subset=[v] + xs)
    d = d[d.groupby("id").year.transform("count") > 1].reset_index(drop=True)
    unit = "sid" if "sid" in d else "id"
    X = design(d, unit=unit, **k)
    if extra is not None:
        X = np.hstack([X, extra(d)])
    U = basis(X)
    A = d[xs].values.astype(float)
    t = d[v].values
    A, t = A - U @ (U.T @ A), t - U @ (U.T @ t)
    XX = np.linalg.inv(A.T @ A)
    b = XX @ A.T @ t
    if not se:
        return b
    e = t - A @ b
    Q = A * e[:, None]
    n, G = len(d), d.id.nunique()
    # station intercepts are nested in the clusters and are not counted
    dof = G / (G - 1) * (n - 1) / (n - (U.shape[1] - d[unit].nunique()) - len(xs))
    covs = [dof * XX @ Q.T @ K @ Q @ XX for K in conley_weights(d)]
    ses = np.array([np.sqrt(np.maximum(np.diag(V), 0)) for V in covs])
    return Fit(
        b=b,
        se=ses.max(0),
        se_station=ses[0],
        se_conley=ses[1],
        covs=covs,
        n=n,
        stations=G,
        r2=1 - (e @ e) / (t @ t),
        resid=e,
        x=A,
        y=t,
        sd_x=A.std(0),
        XX=XX,
        Q=Q,
        dof=dof,
        data=d,
    )


def permutation_p(d, v="tmax", x="idle", draws=1000, seed=1):
    """Swap whole idle histories among stations of the same region and network."""
    U = basis(design(d))
    res = lambda z: z - U @ (U.T @ z)
    a, t = res(d[x].values.astype(float)), res(d[v].values)
    b = a @ t / (a @ a)
    W = idle_table[idle_table.radius == d.radius.iloc[0]].pivot(index="id", columns="year", values=x)
    col = [W.columns.get_loc(y) for y in d.year]
    M = W.fillna(W.mean())
    group = d.drop_duplicates("id").set_index("id").g
    rng, count = np.random.default_rng(seed), 0
    for _ in range(draws):
        swap = pd.concat([pd.Series(rng.permutation(z.index), z.index) for _, z in group.groupby(group)])
        z = res(M.values[M.index.get_indexer(swap[d.id.values].values), col])
        count += abs(z @ t / (z @ z)) >= abs(b)
    return (count + 1) / (draws + 1)


def split_records(d, breaks):
    """Give each station a new intercept after every break; drop summers of unclear date.

    `breaks` has id, y0 (first summer possibly after the break) and y1 (first surely after).
    """
    d = d.copy()
    d["piece"] = 0
    drop = np.zeros(len(d), bool)
    for r in breaks[breaks.id.isin(d.id)].itertuples():
        here = (d.id == r.id).values
        d.loc[here & (d.year >= r.y1).values, "piece"] += 1
        drop |= here & (d.year >= r.y0).values & (d.year < r.y1).values
    d = d[~drop]
    d["sid"] = d.id + "_" + d.piece.astype(str)
    for _ in range(3):
        d = d[d.groupby("sid").year.transform("count") > 1]
        d = d[d.groupby(["g", "year"]).id.transform("count") > 1]
    return d.reset_index(drop=True)


def model_stations():
    """The 85 stations of the main model with coordinates."""
    s = temperature.drop_duplicates("id")
    return s[s.id.isin(build("tmax").id.unique())][["id", "name", "lat", "lon", "net", "g"]].reset_index(drop=True)


def network_pairs(limit_km=20):
    """Stations with a neighbour of the other network within the limit."""
    s = model_stations()
    C, N = s[s.net == "cimis"], s[s.net == "noaa"]
    D = 111.2 * np.hypot(
        N.lat.values[:, None] - C.lat.values,
        (N.lon.values[:, None] - C.lon.values) * np.cos(np.radians(37)),
    )
    return set(N.id[D.min(1) <= limit_km]) | set(C.id[D.min(0) <= limit_km])


def month_fit(d, v, x="idle", net=None, lead=0, exposure=None):
    """Main model for any station-year table `d` (monthly or hourly means)."""
    if exposure is None:
        exposure = local_exposure()
    e = exposure[["id", "year", x]].copy()
    e["year"] -= lead
    d = d.dropna(subset=[v]).merge(e, on=["id", "year"])
    s = model_stations().set_index("id")
    d["net"], d["lat"], d["lon"], d["g"] = (d.id.map(s[c]) for c in ("net", "lat", "lon", "g"))
    d = d[d.id.isin(s.index)]
    if net:
        d = d[d.net == net]
    for _ in range(2):
        d = d[d.groupby(["g", "year"]).id.transform("count") > 1]
        d = d[d.groupby("id").year.transform("count") > 1]
    return fit(d.reset_index(drop=True), v, x)


def local_exposure():
    """Idle share of irrigated land within 15 km (`idle`) and of all land within 2 km (`near`)."""
    r = pd.read_csv(DATA / "idle_rings_by_station.csv")
    r["near"] = (r["r0-0.5"] + 3 * r["r0.5-1"] + 12 * r["r1-2"]) / 16
    share = idle_table[(idle_table.radius == 15) & (idle_table.cropshare > 0.2)]
    return share[["id", "year", "idle"]].merge(r[["id", "year", "near"]], on=["id", "year"])
