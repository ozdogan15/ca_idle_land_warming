"""Drought, remaining crops, greenness, water use and spatial scale.

Tables 2 and S6, section 3.3, and parts of texts S1, S2 and S5.
"""

import _path  # noqa: F401
import numpy as np
import pandas as pd

from cvidle import model as m
from cvidle.grid import Grid
from cvidle.paths import DATA
from cvidle.report import Report

R = Report("02_other_explanations")
G = Grid()
C, I, f = G.crop, G.idle, G.share
stations = m.model_stations()
NEVER = (C.min(0) > 0.8) & (f.max(0) <= 0.10) & np.isfinite(G.ndvi).all(0)  # never-idled cells
CROPLAND = C.min(0) > 0.5


def average(a, ok, least=5):
    return np.where(ok.sum(1) >= least, np.nanmean(np.where(ok, a, np.nan), 1), np.nan)


def weighted(a, w):
    w = np.where(np.isfinite(a), w, 0)
    return (np.nan_to_num(a) * w).sum(1) / w.sum(1)


def surroundings(lat, lon):
    """Conditions of the cropland within 15 km in every summer."""
    k = G.km_from(lat, lon) <= 15
    c, i, nd, et, day = C[:, k], I[:, k], G.ndvi[:, k], G.et[:, k], G.day[:, k]
    still = (c > 0.8) & (f[:, k] < 0.1)  # cells still cropped that summer
    never = np.broadcast_to(NEVER[k], c.shape)
    u = CROPLAND[k]
    return dict(
        share_grid=i.sum(1) / c.sum(1),
        crop_ndvi=average(nd, still),
        crop_et=average(et, still),
        never_ndvi=average(nd, never),
        never_lst=average(day, never),
        all_ndvi=weighted(nd[:, u], c[:, u]),
        all_lst=weighted(day[:, u], c[:, u]),
        et=weighted(et, c),
        idle_of_land=i.sum(1) / k.sum(),
    )


print("cells never more than 10% idle:", NEVER.sum())
S = pd.concat([pd.DataFrame(surroundings(s.lat, s.lon)).assign(id=s.id, year=G.years) for s in stations.itertuples()])
S = S.merge(pd.read_csv(DATA / "station_covariates.csv"), on=["id", "year"])
S = S.merge(pd.read_csv(DATA / "station_reference_et.csv"), on=["id", "year"])
S["water_use"] = S.et / S.eto
d = m.build().merge(S, on=["id", "year"])

print("\nTable 2")
RANGE, CROPS = ["range_jja", "range_mam"], ["crop_ndvi", "crop_et"]
ALL = RANGE + ["ppt"] + CROPS + ["era_tmax"]
for key, x in (
    ("rangeland", RANGE),
    ("rain", ["ppt"]),
    ("reanalysis", ["era_tmax"]),
    ("remaining_crops", CROPS),
    ("all", ALL),
):
    R.fit(f"add_{key}", m.fit(d, xs=["idle"] + x))
R.fit("add_all_2017_24", m.fit(m.build(years=(2017, 2024)).merge(S, on=["id", "year"]), xs=["idle"] + ALL))
R.fit("add_all_greenness", m.fit(d, xs=["idle", "all_ndvi"]))
n = d.dropna(subset=["never_ndvi", "crop_ndvi", "crop_et"]).reset_index(drop=True)
R.fit("never_idled_stations", m.fit(n))
R.fit("add_never_idled_greenness", m.fit(n, xs=["idle", "never_ndvi"]))
R.fit("add_never_idled_next_year", m.fit(d.merge(m.shifted(1), on=["id", "year"]), xs=["next", "never_ndvi"]))

print("\nSurface temperature, C per 100 points")
R.fit("lst_all_cropland", m.fit(d, "all_lst"))
R.fit("lst_never_idled", m.fit(m.prune(d.dropna(subset=["never_lst"])), "never_lst"))

print("\nWater use")
R.add("r2_idle", m.fit(d).r2)
R.add("r2_relative_water_use", m.fit(d, xs="water_use").r2)
R.fit("idle_given_water_use", m.fit(d, xs=["idle", "water_use"]))
R.fit("et_fall_mm", m.fit(d, "et"))
R.fit("per_100_points_of_all_land", m.fit(d, xs="idle_of_land"))
R.fit(
    "daymet_at_stations",
    m.fit(d.merge(pd.read_csv(DATA / "station_gridded_temperature.csv"), on=["id", "year"]), "daymet_tmax"),
)

print("\nTable S6: radius, on the 990 m grid; and idle land by April greenness")
april = G.monthly()[1]
rows = []
for s in stations.itertuples():
    D = G.km_from(s.lat, s.lon)
    o = dict(id=s.id, year=G.years)
    for r in (5, 10, 15, 20, 25, 40, 60):
        k = D <= r
        o[f"c{r}"], o[f"crop{r}"] = I[:, k].sum(1) / C[:, k].sum(1), C[:, k].mean()
    k = D <= 15
    green = april[:, k] > 0.45
    o["green_april"] = (I[:, k] * green).sum(1) / C[:, k].sum(1)
    o["bare_april"] = (I[:, k] * ~green).sum(1) / C[:, k].sum(1)
    rows.append(pd.DataFrame(o))
X = pd.concat(rows)
e = m.build()[["id", "year", "tmax", "net", "lat", "lon", "g"]]
now = e.merge(X, on=["id", "year"])
later = e.merge(X.assign(year=X.year - 1), on=["id", "year"])
least = now.groupby("id")[[f"crop{r}" for r in (5, 10, 15, 20, 25)]].min().min(axis=1)
fixed = now[now.id.isin(least[least > 0.2].index)].reset_index(drop=True)
for r in (5, 10, 15, 20, 25, 40, 60):
    R.fit(f"S6_{r}_fixed", m.fit(fixed, xs=f"c{r}"))
    if r > 5:
        a = m.fit(now, xs=f"c{r}")
        R.fit(f"S6_{r}_all", a)
        R.fit(f"S6_{r}_next", m.fit(later, xs=f"c{r}"))
        R.add(f"S6_{r}_per_swing", a.b[0] * a.sd_x[0])
a = m.fit(now, xs=["green_april", "bare_april"])
R.fit("idle_green_in_april", a, 0)
R.fit("idle_bare_in_april", a, 1)

print("\nPRISM farmland cells (9 km), never-idled control")
from cvidle.prism import Cells  # noqa: E402

P = Cells(G)
W = [surroundings(a, o) for a, o in zip(P.lat, P.lon)]
P.x = {k: np.stack([w[k] for w in W]) for k in ("share_grid", "never_ndvi", "crop_ndvi", "crop_et")}
ok = np.all([np.isfinite(P.x[k]).all(1) for k in P.x], 0)
R.add("prism_cells", P.lat.size)
for key, x in (("prism_idle", ["share_grid"]), ("prism_add_never_idled", ["share_grid", "never_ndvi"])):
    b, se, cells = P.fit(x, ok)
    R.add(key, b[0], se[0], n=int(cells))
R.save()
