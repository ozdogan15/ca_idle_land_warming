"""Main estimate, subsets, placebo with next year's idling, influence and robustness.

Tables 1 and S7, most of text S2, inputs of figure 2.
"""

import _path  # noqa: F401
import numpy as np
import pandas as pd

from cvidle import model as m
from cvidle.paths import DATA
from cvidle.report import Report

R = Report("01_main_model")
d = m.build("tmax")
main = m.fit(d)
R.fit("tmax", main)
R.add("permutation_p", m.permutation_p(d))
R.fit("tmin", m.fit(m.build("tmin"), "tmin"))
R.fit("tmin_2017_24", m.fit(m.build("tmin", years=(2017, 2024)), "tmin"))
R.fit("cimis", m.fit(m.build(net="cimis")))
R.fit("noaa", m.fit(m.build(net="noaa")))
R.fit("2008_16", m.fit(m.build(years=(2008, 2016))))
R.fit("2017_24", m.fit(m.build(years=(2017, 2024))))
R.fit("noaa_2008_16", m.fit(m.build(net="noaa", years=(2008, 2016))))
R.fit("noaa_2017_24", m.fit(m.build(net="noaa", years=(2017, 2024))))
R.fit("next_year", m.fit(d.merge(m.shifted(1), on=["id", "year"]), xs="next"))
R.add("idle_share_min", d.idle.min())
R.add("idle_share_max", d.idle.max())
R.add("r2_cimis", m.fit(m.build(net="cimis")).r2)
R.add("r2_noaa", m.fit(m.build(net="noaa")).r2)

print("\nOther versions of the idle share and the model")
R.fit("orchards_as_cropped", m.fit(m.build(x="idle_orch"), xs="idle_orch"))
R.fit("upwind_only", m.fit(m.build(x="idle_up"), xs="idle_up"))
R.fit("gradients", m.fit(d, gradients=True))
for r in (5, 10, 20, 25):
    R.fit(f"radius_{r}", m.fit(m.build(radius=r)))
everything = pd.read_csv(DATA / "idle_share_all_cropland.csv")
R.fit("all_mapped_cropland", m.fit(d.merge(everything, on=["id", "year"]), xs="idle_all_cropland"))
base = pd.read_csv(DATA / "idle_share_by_base_definition.csv")
for c in ("n1", "n2", "n3", "n5", "n9", "other3"):
    R.fit(f"base_{c}", m.fit(d.merge(base, on=["id", "year"]), xs=c))

print("\nInfluence of years, places and data flags")
w = pd.Series(main.x[:, 0] ** 2).groupby(main.data.year.values).sum()
R.add("information_share_2022", (w / w.sum())[2022])
drop = {y: m.fit(m.prune(d[d.year != y]), se=False)[0] for y in range(2008, 2025)}
R.add("drop_a_year_min", min(drop.values()))
R.add("drop_a_year_max", max(drop.values()))
drop = [m.fit(d[d.id != i].reset_index(drop=True), se=False)[0] for i in d.id.unique()]
R.add("drop_a_station_min", min(drop))
R.add("drop_a_station_max", max(drop))
R.fit("without_2022", m.fit(m.prune(d[d.year != 2022])))
R.fit("without_droughts", m.fit(m.prune(d[~d.year.isin([2014, 2015, 2021, 2022])])))
R.fit("north", m.fit(d[d.lat > 38]))
R.fit("south", m.fit(d[d.lat <= 38]))
R.fit("airports", m.fit(m.prune(d[d.id.str.startswith("USW")])))
strict = pd.read_csv(DATA / "cimis_summer_tmax_strict_flags.csv").rename(columns={"tmax": "strict"})
q = d.merge(strict, on=["id", "year"], how="left")
q["tmax"] = np.where(q.net == "cimis", q.strict, q.tmax)
q = m.prune(q.dropna(subset=["tmax"]))
R.fit("strict_flags", m.fit(q))
R.fit("strict_flags_cimis", m.fit(q[q.net == "cimis"]))

# errors also shared by all stations in a year (two-way clustering)
q, f = main.x[:, 0] * main.resid, main
by = lambda k: (pd.Series(q).groupby(k.values).sum() ** 2).sum()
T = d.year.nunique()
groups = d.groupby(["g", "year"]).ngroups
adjust = (f.n - 1) / (f.n - groups - 1)
G = f.stations
V = by(f.data.id) * G / (G - 1) * adjust + by(f.data.year) * T / (T - 1) * adjust - q @ q
R.add("se_shared_within_year", np.sqrt(V) / (main.x[:, 0] ** 2).sum())

print("\nSingle droughts: change on change")
for a, b in ((2011, 2014), (2011, 2015), (2019, 2022)):
    e = d[d.year.isin([a, b])]
    e = e[e.groupby("id").year.transform("count") == 2].reset_index(drop=True)
    R.fit(f"change_{a}_{b}", m.fit(e))

print("\nYear-to-year changes: idling rising and falling")
e = d.sort_values(["id", "year"])
e["dI"], e["dT"] = e.groupby("id").idle.diff(), e.groupby("id").tmax.diff()
e = e[e.groupby("id").year.diff() == 1]
e["up"], e["down"] = e.dI.clip(lower=0), e.dI.clip(upper=0)
center = lambda c: (e[c] - e.groupby(["g", "year"])[c].transform("mean")).values
y, X = center("dT"), np.column_stack([center("up"), center("down")])
XX = np.linalg.inv(X.T @ X)
b = XX @ X.T @ y
Q = (X * (y - X @ b)[:, None]) @ XX
G, n = e.id.nunique(), len(e)
dof = G / (G - 1) * (n - 1) / (n - e.groupby(["g", "year"]).ngroups - 2)
se = np.sqrt(dof * np.maximum(*[np.diag(Q.T @ K @ Q) for K in m.conley_weights(e)]))
for i, k in enumerate(("idling_rises", "idling_falls")):
    R.add(k, b[i], se[i], b[i] - m.CI * se[i], b[i] + m.CI * se[i], n, G)

print("\nHot days and vapor pressure")
h = d.merge(pd.read_csv(DATA / "station_hot_days_and_vapor.csv"), on=["id", "year"])
s = h.dropna(subset=["hot10"])
R.fit("hottest_10_days", m.fit(s, "hot10"))
R.fit("days_38C", m.fit(s, "days38"))
R.add("mean_days_38C", s.days38.mean())
v = s.dropna(subset=["vapor"]).reset_index(drop=True)
R.fit("vapor_cimis", m.fit(v[v.net == "cimis"], "vapor"))

print("\nTable S7: usual idle share and its variability, each with its own effect in every year")


def by_year(columns):
    def extra(e):
        yr = pd.get_dummies(e.year).values.astype(float)
        s = {"usual": e.groupby("id").idle.transform("mean"), "swing": e.groupby("id").idle.transform("std")}
        return np.hstack([yr * (s[c] - s[c].mean()).values[:, None] for c in columns])

    return extra


for net in (None, "cimis", "noaa"):
    e, lab = m.build(net=net), net or "all"
    R.fit(f"S7_{lab}_trends", m.fit(e, trend=True))
    R.fit(f"S7_{lab}_usual", m.fit(e, extra=by_year(["usual"])))
    R.fit(f"S7_{lab}_usual_swing", m.fit(e, extra=by_year(["usual", "swing"])))
print("\nSummers with a suspicious month: over 3 C from the usual difference to neighbors within 60 km")
T = pd.read_csv(DATA / "station_month_temperature.csv")
s = m.model_stations().set_index("id")
odd = set()
for month in (6, 7, 8):
    W = T[T.month == month].pivot(index="year", columns="id", values="tmax")
    la, lo = s.lat[W.columns].values, s.lon[W.columns].values
    for i, name in enumerate(W):
        km = 111.2 * np.hypot(la - la[i], (lo - lo[i]) * 0.8)
        near = [j for j in np.argsort(km, kind="stable") if j != i and km[j] <= 60][:8]
        gap = W[name] - W.iloc[:, near].median(axis=1)
        odd |= {(name, y) for y in gap.index[(gap - gap.median()).abs() > 3]}
q = m.prune(d[[k not in odd for k in zip(d.id, d.year)]])
R.add("suspicious_summers", sum(k in odd for k in zip(d.id, d.year)))
R.fit("without_suspicious_summers", m.fit(q))
R.fit("without_suspicious_summers_cimis", m.fit(m.prune(q[q.net == "cimis"])))

print("\nFew stations with a wide range of idle shares")
wide = d.groupby("id").idle.agg(np.ptp)
R.add("stations_ranging_over_30_points", (wide > 0.3).sum())
e = d[(d.net == "noaa") & ~d.id.isin(wide.index[wide > 0.3])]
R.fit("noaa_without_wide_range", m.fit(m.prune(e)))
R.save()
