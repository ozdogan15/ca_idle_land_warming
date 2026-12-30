"""Station pairs after Fu et al. (2022). Text S6, figure S7."""

import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats

from cvidle.grid import Grid
from cvidle.model import idle_table, temperature
from cvidle.report import Report
from cvidle.style import base, save

R = Report("06_station_pairs")
Y = np.arange(2008, 2025)
WET, DRY = [2011, 2017, 2019, 2023], [2014, 2015, 2021, 2022]
rng = np.random.default_rng(1)

P = temperature.copy()
P["tmean"] = (P.tmax + P.tmin) / 2
s = P.groupby("id")[["lat", "lon"]].last().join(idle_table.groupby(["id", "radius"]).cropshare.first().unstack())
W = {v: P.pivot_table(index="id", columns="year", values=v).reindex(columns=Y) for v in ("tmean", "tmax", "tmin")}
X15 = idle_table[idle_table.radius == 15].pivot(index="id", columns="year", values="idle").reindex(columns=Y)


def km(a, b):
    return 111.2 * np.hypot(s.lat[a] - s.lat[b], (s.lon[a] - s.lon[b]) * np.cos(np.radians(37)))


def make_pairs(same_network=False, clean=False, radius=5):
    """Irrigated: >50% cropland. Control: <10% within 5 km, nearest with 12 shared summers."""
    T = W["tmax"]
    irrigated = [i for i in s.index if s[radius][i] > 0.5 and i in T.index]
    controls = [i for i in s.index if s[5][i] < 0.1 and (not clean or s[15][i] < 0.2) and i in T.index]
    out = []
    for i in irrigated:
        ok = [
            j
            for j in controls
            if j != i
            and (T.loc[i].notna() & T.loc[j].notna()).sum() >= 12
            and (not same_network or i.startswith("CIMIS") == j.startswith("CIMIS"))
        ]
        if ok:
            out.append((i, min(ok, key=lambda q: km(i, q))))
    return pd.DataFrame(out, columns=["irrigated", "control"])


def pettitt(x):
    n = len(x)
    U = np.array([np.sign(x[:t, None] - x[None, t:]).sum() for t in range(1, n)])
    k = np.abs(U).argmax()
    top = lambda z: max(abs(np.sign(z[:t, None] - z[None, t:]).sum()) for t in range(1, n))
    return k + 1, np.mean([top(rng.permutation(x)) >= abs(U[k]) for _ in range(4000)])


def gap(pairs, v):
    return W[v].loc[pairs.control].values - W[v].loc[pairs.irrigated].values


def warming(g, wet=WET):
    return np.nanmean(g[:, np.isin(Y, wet)], 1)[:, None] - g


def boot(pairs, f, draws, rng):
    """Resample the control stations, which are shared between pairs."""
    g = [np.where(pairs.control.values == c)[0] for c in pairs.control.unique()]
    r = [f(np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])) for _ in range(draws)]
    return np.nanpercentile(r, [2.5, 97.5])


def within(z, ok, years=True):
    z = np.where(ok, z, np.nan)
    for _ in range(60 if years else 1):
        z = z - np.nanmean(z, 1, keepdims=True)
        if years:
            z = z - np.nanmean(z, 0, keepdims=True)
    return z


def slope(y, x, years=True):
    ok = np.isfinite(y) & np.isfinite(x)
    a, b = within(y, ok, years), within(x, ok, years)
    return np.nansum(a * b) / np.nansum(b * b)


print("Lasting change in idling or evapotranspiration (Pettitt test)")
G = Grid()
flat = lambda a: a.reshape(17, -1)
valley = flat(G.idle).sum(1) / flat(G.crop).sum(1)
et = np.array([np.nansum(e * c) / np.where(np.isfinite(e), c, 0).sum() for e, c in zip(G.et, G.crop)])
R.add("pettitt_idle_p", pettitt(valley)[1])
k, p = pettitt(et)
R.add("et_break_after_year", Y[k - 1])
R.add("pettitt_et_p", p)
R.add("et_change_after_2016_mm", et[Y > 2016].mean() - et[Y <= 2016].mean())
for y, v in zip(Y, valley):
    R.add(f"valley_idle_{y}", v)

print("\nDry minus wet years, and slopes within pairs")
designs = {"nearest": {}, "clean": dict(clean=True), "same_network": dict(same_network=True), "15km": dict(radius=15)}
for name, options in designs.items():
    q = make_pairs(**options)
    R.add(f"{name}_pairs", len(q), stations=q.control.nunique())
    x = X15.loc[q.irrigated].values
    following = np.column_stack([x[:, 1:], np.full(len(x), np.nan)])
    everyone = np.arange(len(q))
    for v in ("tmean", "tmax", "tmin"):
        g = warming(gap(q, v))
        e = np.nanmean(g[:, np.isin(Y, DRY)], 1)
        lo, hi = boot(q, lambda i: np.nanmean(e[i]), 2000, rng)
        R.add(f"{name}_{v}_dry_minus_wet", np.nanmean(e), lo=lo, hi=hi)
        for lab, z, years in (("pair_effects", x, False), ("slope", x, True), ("next_year", following, True)):
            f = lambda i: slope(g[i], z[i], years)
            lo, hi = boot(q, f, 500, rng)
            R.add(f"{name}_{v}_{lab}", f(everyone), lo=lo, hi=hi)

q = make_pairs()
x, g = X15.loc[q.irrigated].values, -gap(q, "tmax")
xi = 100 * (np.nanmean(x[:, np.isin(Y, DRY)]) - np.nanmean(x[:, np.isin(Y, WET)]))
R.add("idling_dry_minus_wet_points", xi)
yearly, X = np.nanmean(warming(gap(q, "tmax")), 0), np.nanmean(x, 0)
r = stats.pearsonr(yearly, X)
R.add("yearly_r", r[0])
R.add("yearly_r_p", r[1])

rng_b = np.random.default_rng(1)
for v in ("tmean", "tmax"):
    z = gap(q, v)
    e = np.nanmean(z[:, Y <= 2016], 1) - np.nanmean(z[:, Y > 2016], 1)
    lo, hi = boot(q, lambda i: np.nanmean(e[i]), 2000, rng_b)
R.add("after_2016_tmax", np.nanmean(e), lo=lo, hi=hi)


def curvature(i):
    a, z = g[i], x[i]
    ok = np.isfinite(a) & np.isfinite(z)
    M = np.column_stack([within(z, ok)[ok], within(z**2, ok)[ok]])
    return np.linalg.lstsq(M, within(a, ok)[ok], rcond=None)[0][1]


lo, hi = boot(q, curvature, 300, np.random.default_rng(1))
R.add("curvature", curvature(np.arange(len(q))), lo=lo, hi=hi)

print("\nThreshold recipe applied to steady warming without a threshold")


def crossing(x, y):
    c = np.polyfit(x, y, 2)
    r = np.roots(c)
    r = r[np.isreal(r)].real
    up = [z for z in r if np.polyval(np.polyder(c), z) > 0]
    return up[0] if up else np.nan


t = np.linspace(0, 0.88, 54)
for years in (10, 27, 40):
    z = [crossing(t, 0.8 * (t - t[:years].mean()) + rng.normal(0, 0.12, 54)) for _ in range(1000)]
    R.add(f"false_threshold_{years}_year_baseline", np.nanmedian(z))
R.save()

# ---- figure S7
plt = base(9)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
BL, OR = "#2166ac", "#b35806"
a = ax[0]
a.axhline(0, color=".7", lw=0.8)
a.plot(Y, yearly, "o-", color=OR, ms=4)
a.set_ylabel("Irrigated sites warmed relative\nto controls, Tmax (°C)", color=OR)
b = a.twinx()
b.spines["right"].set_visible(True)
b.plot(Y, 100 * X, "s--", color=BL, ms=3, lw=1)
b.set_ylabel("Idle irrigated land around irrigated sites (%)", color=BL)
a.set_title(f"(a) Yearly mean of {len(q)} pairs", loc="left")
a = ax[1]
c, t = np.polyfit(100 * X, yearly, 2), np.linspace(100 * X.min(), 100 * X.max(), 50)
a.axhline(0, color=".7", lw=0.8)
a.plot(t, np.polyval(c, t), color=".2")
a.scatter(100 * X, yearly, color=OR, s=22, zorder=3)
a.set_xlabel("Idle irrigated land (%)")
a.set_ylabel("Tmax change (°C)")
a.set_title(f"(b) Fu et al. threshold plot (r = {r[0]:.2f})", loc="left")
a = ax[2]
ok = np.isfinite(g) & np.isfinite(x)
u, v = 100 * within(x, ok)[ok], within(g, ok)[ok]
k = pd.qcut(u, 10, labels=False)
m = np.array([(u[k == i].mean(), v[k == i].mean(), v[k == i].std() / np.sqrt((k == i).sum())) for i in range(10)]).T
a.axhline(0, color=".7", lw=0.8)
a.scatter(u, v, s=6, color=".75")
a.errorbar(m[0], m[1], yerr=1.96 * m[2], fmt="o", color=OR, ms=5)
t, slope_c = np.array([u.min(), u.max()]), (u @ v) / (u @ u)
a.plot(t, slope_c * t, color=".2")
a.set_ylim(-1.5, 1.5)
a.set_xlabel("Idle irrigated land anomaly (points)")
a.set_ylabel("Irrigated minus control Tmax,\nrelative to pair and year (°C)")
a.set_title(f"(c) Pair by pair (slope {100 * slope_c:.1f})", loc="left")
fig.tight_layout()
save(fig, "figure_S7")
