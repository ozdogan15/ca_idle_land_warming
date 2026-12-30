"""Size of the warming, surface energy balance, air heat budget, irrigated minus dry places.

Section 3.5, text S5, table S9, figure S6, two rows of table S10. Run after 03_timing.py.
"""

import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from cvidle import model as m
from cvidle.grid import Grid, disk
from cvidle.paths import DATA, RESULTS
from cvidle.prism import block_mean
from cvidle.report import Report
from cvidle.style import BLUE, GRID, base, save

R = Report("08_size_and_heat_budget")
G = Grid()
C, I, Y = G.crop, G.idle, G.years
mean_crop = C.mean(0)


def nearby(radius):
    """Idle share within `radius` of every cell and year, and the farmland cells to use."""
    k = disk(radius)
    around = lambda a: fftconvolve(a, k, "same")
    share = {y: around(I[Y == y][0]) / np.maximum(around(C[Y == y][0]), 1) for y in (2019, 2022)}
    return share[2022] - share[2019], around(mean_crop) > 0.2 * k.sum()


print("Observed change in idling, 2019 to 2022, cells with more than half farmland")
change, near_farms = nearby(15)
ok = near_farms & (mean_crop > 0.5)
x, w = change[ok], mean_crop[ok] / mean_crop[ok].sum()
o = np.argsort(x)
R.add("median_rise_points", 100 * x[o][np.searchsorted(np.cumsum(w[o]), 0.5)])
R.add("share_rising_over_20_points", w[x > 0.2].sum())
R.add("largest_rise_points", 100 * x.max())

print("\nImplied warming")
fits = {
    k: m.fit(m.build(**v))
    for k, v in {
        "15km": {},
        "10km": dict(radius=10),
        "25km": dict(radius=25),
        "noaa": dict(net="noaa"),
        "cimis": dict(net="cimis"),
    }.items()
}
for key, radius in (("15km", 15), ("10km", 10), ("25km", 25), ("noaa", 15), ("cimis", 15)):
    change, near_farms = nearby(radius)
    ok = near_farms & (mean_crop > 0.3)
    b, se = fits[key].b[0], fits[key].se[0]
    v, w = change[ok] * b, mean_crop[ok] / mean_crop[ok].sum()
    R.add(f"largest_warming_{key}", v.max(), v.max() * se / b)
    if key == "15km":
        R.add("share_below_0.1C", w[v < 0.1].sum())
        R.add("share_above_0.4C", w[v > 0.4].sum())
        edges = [-9, 0, 0.1, 0.2, 0.4, 0.6, 9]
        bars = [100 * w[(v >= a) & (v < b)].sum() for a, b in zip(edges[:-1], edges[1:])]
b, se = fits["15km"].b[0], fits["15km"].se[0]
R.add("fallow_20_percent", 0.2 * b, lo=0.2 * (b - m.CI * se), hi=0.2 * (b + m.CI * se))
for net in ("noaa", "cimis"):
    R.add(f"fallow_20_percent_{net}", 0.2 * fits[net].b[0])

plt = base(9)
fig, a = plt.subplots(figsize=(6, 3.4))
a.bar(range(6), bars, width=0.62, color=BLUE)
for i, v in enumerate(bars):
    a.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
a.set_xticks(range(6))
a.set_xticklabels(["No warming", "0–0.1", "0.1–0.2", "0.2–0.4", "0.4–0.6", "Over 0.6"])
a.set_xlabel("Extra summer daytime warming implied by the 2019–2022 rise in idling (°C)")
a.set_ylabel("Share of Valley farmland (%)")
a.grid(axis="y", color=GRID, lw=0.6)
a.set_axisbelow(True)
a.tick_params(length=0)
a.set_ylim(0, max(bars) * 1.15)
save(fig, "figure_S6")

print("\nSurface energy balance where cells switch between cropped and idle (after Lee et al. 2011)")
z = np.load(DATA / "surface_energy_inputs.npz")
V = {n: np.full((17, C[0].size), np.nan, "float32") for n in z["names"]}
for j, n in enumerate(z["names"]):
    V[n][:, z["cell"]] = z["values"][:, j]
    V[n] = V[n].reshape(C.shape)
P, f = G.switching(), G.share
crop, idle = (f < 0.2) & P, (f > 0.8) & P
mean = lambda a, k: float(np.nanmean(np.nanmean(np.where(k, a, np.nan), 0)[P]))
summer_et = G.monthly()[0][:, 2:5].sum(1)
sun, sky = (mean(V[k], P) / 86400 / 30.67 for k in ("solar_down", "longwave_down"))  # monthly totals to W/m2
ta = mean(V["air_temperature"], P)
wind = pd.read_csv(DATA / "cimis_mean_wind.csv").mean_summer_wind_2m[0]
albedo = [mean(V["albedo"], k) for k in (crop, idle)]
latent = [mean(summer_et, k) / 92 * 28.4 for k in (crop, idle)]
R.add("albedo_cropped", albedo[0])
R.add("albedo_idle", albedo[1])
R.add("latent_heat_cropped", latent[0])
R.add("latent_heat_idle", latent[1])
rise = [mean(getattr(G, k), idle) - mean(getattr(G, k), crop) for k in ("day", "night")]
R.add("satellite_surface_warming", np.mean(rise))
SIGMA, RHO_CP = 5.67e-8, 1.15 * 1005
lam = 1 / (4 * SIGMA * ta**3)


def resistance(h):
    """Aerodynamic resistance for a canopy of height h (m), wind at 2 m."""
    return np.log((2 - 0.667 * h) / (0.123 * h)) * np.log((2 - 0.667 * h) / (0.0123 * h)) / (0.41**2 * wind)


def excess(a, le, r):
    """Surface minus air temperature."""
    net = (1 - a) * sun + sky - SIGMA * ta**4
    return (net - le) / (RHO_CP / r + 1 / lam)


first = excess(albedo[0], latent[0], resistance(0.5))
R.add("predicted_surface_warming", excess(albedo[1], latent[1], resistance(0.5)) - first)
R.add("predicted_if_idle_is_smoother", excess(albedo[1], latent[1], resistance(0.05)) - first)

print("\nHeat budget of the afternoon mixed layer, per 100 points idled (table S9)")
exposure = pd.concat(
    [
        pd.DataFrame(
            {
                "id": s.id,
                "year": Y,
                "et": np.nansum(G.et[:, k] * C[:, k], 1) / np.where(np.isfinite(G.et[:, k]), C[:, k], 0).sum(1),
                "land": C[:, k].sum(1) / k.sum(),
            }
        )
        for s in m.model_stations().itertuples()
        for k in [G.km_from(s.lat, s.lon) <= 15]
    ]
)
et_fall = -m.fit(m.build().merge(exposure, on=["id", "year"]), "et").b[0]
R.add("et_fall_mm", et_fall)
R.add("et_fall_over_field_swap", et_fall / ((latent[0] - latent[1]) * 92 / 28.4))
share_irrigated = exposure.groupby("id").land.mean().mean()  # mean of the stations
R.add("irrigated_share_of_land_within_15km", share_irrigated)
flux = et_fall / 92 * 28.4 * 24 / 11 * share_irrigated  # W/m2, daytime evaporation in 11 hours


def layer(depth, wind=3.0):
    t = 15000 / wind  # seconds to cross 15 km
    warming = 0.75 * flux * 1.25 * t / (1156 * depth)
    vapor = -flux * t / (2.45e6 * 1.15 * depth) * 101.3 / 0.622
    return warming, vapor


for h in (540, 650, 1000):
    R.add(f"budget_{h}m_warming", layer(h)[0], lo=layer(h, 4)[0], hi=layer(h, 2)[0])
    R.add(f"budget_{h}m_vapor", layer(h)[1])
observed = pd.read_csv(RESULTS / "03_timing.csv").set_index("key").value["hour_17_vapor"]
R.add("share_of_drying_explained", layer(650)[1] / observed)

print("\nHeavily minus lightly irrigated places against yearly idling (after Bonfils and Lobell 2007)")


def yearly(y, x):
    """Slope on x with a linear trend; errors allow serial correlation to two years."""
    X = np.column_stack([np.ones(17), Y - Y.mean(), x])
    V = np.linalg.inv(X.T @ X)
    b = V @ X.T @ y
    u = X * (y - X @ b)[:, None]
    M = u.T @ u
    for lag in (1, 2):
        S = u[lag:].T @ u[:-lag]
        M += (1 - lag / 3) * (S + S.T)
    return b[2], np.sqrt((V @ M @ V)[2, 2] * 17 / 14)


p = np.load(DATA / "prism_9km.npz")
h, w = p["z"].shape
irrigated, idled = block_mean(mean_crop, h, w), block_mean(I, h, w)
la, lo = block_mean(G.lat, h, w), block_mean(G.lon, h, w)
box = (p["z"] < 500) & np.isfinite(p["tmax"]).all(0) & (la > 34.75) & (la < 40.25) & (lo > -126.25) & (lo < -118.25)
heavy, light = (irrigated > 0.5), (irrigated > 0.001) & (irrigated < 0.1)
R.add(
    "heavy_minus_light_prism",
    *yearly(p["tmax"][:, box & heavy].mean(1) - p["tmax"][:, box & light].mean(1), idled[:, box & heavy].mean(1)),
)
valley = box & (p["cv"] > 0.5)
q = m.temperature.copy()
q["share"] = q.id.map(m.idle_table[m.idle_table.radius == 5].groupby("id").cropshare.first())
q = q.dropna(subset=["share", "tmax"])
q = q[q.groupby("id").year.transform("count") >= 12]
q["a"] = q.tmax - q.groupby("id").tmax.transform("mean")
gap = q[q.share > 0.5].groupby("year").a.mean() - q[q.share < 0.1].groupby("year").a.mean()
R.add("heavy_minus_light_stations", *yearly(gap.reindex(Y).values, idled[:, valley & heavy].mean(1)))
R.save()
