"""Differences between the networks: surroundings, documented station changes, jumps.

Sections 3.4 and text S4, table S8. The search for jumps uses November-March data only, so
summer idling cannot produce them.
"""

import _path  # noqa: F401
import numpy as np
import pandas as pd

from cvidle import model as m
from cvidle.paths import DATA, RESULTS
from cvidle.report import Report

R = Report("04_station_records")
LEAST = 8  # months on each side of a jump


def best_split(x):
    n = len(x)
    k = np.arange(LEAST, n - LEAST + 1)
    if len(k) < 1:
        return 0, 0, 0
    c = np.cumsum(x)
    a, b = c[k - 1] / k, (c[-1] - c[k - 1]) / (n - k)
    s = np.sqrt(np.maximum((x**2).sum() - k * a**2 - (n - k) * b**2, 1e-9) / (n - 2))
    t = np.abs(b - a) / (s * np.sqrt(1 / k + 1 / (n - k)))
    i = t.argmax()
    return t[i], k[i], (b - a)[i]


def segment(x, offset, rng, out):
    """Binary segmentation; a jump must reach 0.4 C and exceed the 95% level in AR(1) noise."""
    t, k, shift = best_split(x)
    if k == 0:
        return
    y = np.concatenate([x[:k] - x[:k].mean(), x[k:] - x[k:].mean()])
    r = np.clip((y[1:] @ y[:-1]) / (y @ y), 0, 0.8)
    e = rng.standard_normal((300, len(x) + 20))
    for j in range(1, e.shape[1]):
        e[:, j] += r * e[:, j - 1]
    if t > np.quantile([best_split(q)[0] for q in e[:, 20:]], 0.95) and abs(shift) >= 0.4:
        out.append((offset + k, shift))
        segment(x[:k], offset, rng, out)
        segment(x[k:], offset + k, rng, out)


def find_jumps(ids):
    W = pd.read_csv(DATA / "winter_month_tmax.csv")
    W["month"] = pd.PeriodIndex(W.month, freq="M")
    W = W.pivot(index="month", columns="id", values="tmax")
    W = W - W.groupby(W.index.month).transform("mean")
    W = W.loc[:, W.notna().sum() >= 20]
    s = pd.read_csv(DATA / "winter_stations.csv").set_index("id")
    W = W[[i for i in W if i in s.index]]
    la, lo = s.lat[W.columns].values, s.lon[W.columns].values
    km = 111.2 * np.hypot(la[:, None] - la, (lo[:, None] - lo) * np.cos(np.radians(37)))
    rows = []
    for i, name in enumerate(W):
        if name not in ids:
            continue
        near = [k for k in np.argsort(km[i], kind="stable") if k != i and km[i, k] <= 60][:8]
        N = W.iloc[:, near]
        x = (W.iloc[:, i] - N.where(N.notna().sum(axis=1) >= 3).median(axis=1)).dropna()
        out = []
        segment(x.values, 0, np.random.default_rng(sum(map(ord, name))), out)
        rows += [(name, x.index[k - 1], x.index[k], v) for k, v in out]
    B = pd.DataFrame(rows, columns=["id", "last_before", "first_after", "shift"])
    a, b = pd.PeriodIndex(B.last_before), pd.PeriodIndex(B.first_after)
    B["y0"] = np.where(a.month <= 5, a.year, a.year + 1)
    B["y1"] = np.where(b.month <= 5, b.year, b.year + 1)
    return B


d = m.build()
s = m.model_stations()
jumps = find_jumps(set(s.id))
jumps.to_csv(RESULTS / "station_jumps.csv", index=False)
R.add("stations_with_jumps", jumps.id.nunique())
noaa = set(s.id[s.net == "noaa"])


def nets(e):
    return [("both", e)] + [(n, e[e.net == n].reset_index(drop=True)) for n in ("cimis", "noaa")]


print("\nRecords split at jumps")
for lab, e in nets(d):
    R.fit(f"split_jumps_{lab}", m.fit(m.split_records(e, jumps)))
clean = d[~d.id.isin(jumps.id)]
R.fit("no_jumps", m.fit(clean[clean.groupby(["g", "year"]).id.transform("count") > 1]))


def gap(e, se=True):
    e = e.assign(extra=e.idle * (e.net == "cimis"))
    return m.fit(e, xs=["idle", "extra"], se=se)


R.fit("gap", gap(d), 1)
R.fit("gap_split_jumps", gap(m.split_records(d, jumps)), 1)
rng, G = np.random.default_rng(1), []
for _ in range(150):
    z = jumps.assign(y0=rng.integers(2010, 2024, len(jumps)))
    z["y1"] = z.y0 + (jumps.y1 - jumps.y0)
    G.append(gap(m.split_records(d, z), False)[1])
R.add("gap_split_random_dates", np.mean(G))

print("\nRecords split at documented changes")
C = pd.read_csv(DATA / "noaa_station_changes.csv")
t = pd.to_datetime(C.date)
C["y0"], C["y1"] = t.dt.year + (t.dt.month >= 9), t.dt.year + (t.dt.month >= 6)
R.add("documented_changes", len(C))
R.add("documented_change_stations", C.id.nunique())
R.fit("split_documented_noaa", m.fit(m.split_records(d[d.net == "noaa"], C)))
R.fit("split_documented_both", m.fit(m.split_records(d, C)))
R.fit("gap_split_documented", gap(m.split_records(d, C)), 1)
J = jumps[jumps.id.isin(noaa) & (jumps.last_before < pd.Period("2024-06"))]
R.add("noaa_jumps", len(J))
near = [
    any(c.id == j.id and j.last_before - 3 <= pd.Period(c.date[:7], "M") <= j.first_after + 3 for c in C.itertuples())
    for j in J.itertuples()
]
R.add("noaa_jumps_near_documented_change", sum(near))

print("\nNeighbors of the other network within 20 km")
near = m.network_pairs()
for n in ("cimis", "noaa"):
    R.fit(f"neighbors_{n}", m.fit(m.build(net=n).query("id in @near")))
T, F = (d.pivot(index="year", columns="id", values=v) for v in ("tmax", "idle"))
N, P = s[s.net == "noaa"], []
for c in s[s.net == "cimis"].itertuples():
    km = 111.2 * np.hypot(N.lat - c.lat, (N.lon - c.lon) * np.cos(np.radians(37)))
    j = N.id[km.idxmin()]
    if km.min() <= 20:
        q = pd.DataFrame({"tmax": T[c.id] - T[j], "idle": (F[c.id] + F[j]) / 2}).reset_index()
        P.append(q.assign(id=c.id, lat=c.lat, lon=c.lon, g=str(int(c.lat > 38))))
R.fit("pair_gap", m.fit(m.prune(pd.concat(P).dropna())))

print("\nSurroundings (table S8)")
U = d.merge(pd.read_csv(DATA / "station_surroundings.csv"), on="id").merge(m.shifted(1), on=["id", "year"], how="left")
one = U.drop_duplicates("id")
U["town"] = U.idle * (U.dev1000 - one.dev1000.mean()) / one.dev1000.std()
U["cim"] = U.idle * ((U.net == "cimis") - (one.net == "cimis").mean())
f = m.fit(U, xs=["idle", "cim", "town"])
R.fit("gap_given_developed_land", f, 1)
R.fit("developed_land_effect", f, 2)
U = U[U.net == "noaa"]
air = U.id.str.startswith("USW")
rules = {
    "farm": ~air & (U.crop1000 >= 0.5),
    "farm_300m": ~air & (U.crop1000 >= 0.5) & (U.crop300 >= 0.5),
    "farm_5km": ~air & (U.crop1000 >= 0.5) & (U.crop5000 >= 0.5),
    "not_town": ~air & (U.dev1000 <= 0.5),
}


def trim(e, x):
    e = e.dropna(subset=[x])
    e = e[e.groupby(["g", "year"]).id.transform("count") > 1]
    return e[e.groupby("id").year.transform("count") > 1].reset_index(drop=True)


for lab, k in rules.items():
    e = U[k]
    R.add(f"S8_{lab}_stations", e.id.nunique(), n=len(e))
    R.fit(f"S8_{lab}", m.fit(trim(e, "idle")))
    R.fit(f"S8_{lab}_next_year", m.fit(trim(e, "next"), xs="next"))
e = U.assign(a=U.idle * rules["not_town"], b=U.idle * ~rules["not_town"])
f = m.fit(e, xs=["a", "b"])
R.add("not_town_minus_others", f.b[0] - f.b[1], max(np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]) for V in f.covs))
R.save()
