"""Idle land close to a station, and distance to the nearest center of idling.

Text S3, figure S5, one row of table S10.
"""

import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy import ndimage as nd
from scipy.signal import fftconvolve

from cvidle import model as m
from cvidle.grid import Grid, disk
from cvidle.paths import DATA, RESULTS
from cvidle.prism import Cells
from cvidle.report import Report
from cvidle.style import BLUE, GRID, MUTED, ORANGE, base, save

R = Report("07_distance")
d = m.build()
rings = pd.read_csv(DATA / "idle_rings_by_station.csv")
near = rings[["id", "year", "r0-0.5"]].rename(columns={"r0-0.5": "near"})
R.fit("within_500m", m.fit(d.merge(near, on=["id", "year"]), xs="near"))
R.fit("within_500m_next_year", m.fit(d.merge(near.assign(year=near.year - 1), on=["id", "year"]), xs="near"))

# A center is a connected area of at least 25 km2 where idle land, averaged over 5 km, exceeds
# (or, for low-idling centers, falls below) that place's 17-year mean by 15 points of all land.
G = Grid()
k = disk(5)
smooth = np.stack([fftconvolve(a, k / k.sum(), "same") for a in G.idle])
anomaly = smooth - smooth.mean(0)
BANDS = [(0, 10), (10, 20), (20, 30), (30, 50)]
NAMES = [f"{side}{a}-{b}" for side in ("more", "less") for a, b in BANDS]


def centers(sign):
    out = []
    for e in anomaly:
        lab, n = nd.label(sign * e >= 0.15, np.ones((3, 3)))
        size = nd.sum_labels(np.ones_like(e), lab, range(1, n + 1)) * 0.98
        w = np.abs(e)
        keep = [i + 1 for i in range(n) if size[i] >= 25]
        c = [[np.average(z[lab == i], weights=w[lab == i]) for z in (G.lat, G.lon)] for i in keep]
        out.append(np.array(c).reshape(-1, 2))
    return out


CENTERS = {"more": centers(1), "less": centers(-1)}


def bands(lat, lon):
    """Places x years x 8 indicator variables: distance to centers of more and of less idling."""
    out = []
    for side in ("more", "less"):
        D = np.full((len(lat), 17), 999.0)
        for j, c in enumerate(CENTERS[side]):
            if len(c):
                dy, dx = lat[:, None] - c[:, 0], (lon[:, None] - c[:, 1]) * np.cos(np.radians(37))
                D[:, j] = (111.2 * np.hypot(dy, dx)).min(1)
        out += [((D >= a) & (D < b)).astype(float) for a, b in BANDS]
    return np.stack(out, -1)


s = m.model_stations()
Z = pd.DataFrame(bands(s.lat.values, s.lon.values).reshape(-1, 8), columns=NAMES)
Z["id"], Z["year"] = np.repeat(s.id.values, 17), np.tile(G.years, len(s))
rows = []
for lab, shift in (("stations", 0), ("stations_next_year", 1)):
    e = d.merge(Z.assign(year=Z.year - shift), on=["id", "year"])
    use = [x for x in NAMES if e.loc[e[x] > 0, "id"].nunique() >= 5]
    f = m.fit(e, xs=use)
    for i, x in enumerate(use):
        if x.startswith("more"):
            R.fit(f"{lab}_{x}", f, i)
            rows.append((lab, x[4:], f.b[i], f.se[i]))
    R.add(f"{lab}_within_10km_count", e.loc[e["more0-10"] > 0, "id"].nunique())

P = Cells(G)
B = bands(P.lat, P.lon)
P.x = {x: B[..., i] for i, x in enumerate(NAMES)}
R.add("prism_cells", P.lat.size)
for lab, years in (("prism_2008_24", (2008, 2024)), ("prism_2017_24", (2017, 2024))):
    b, se, _ = P.fit(NAMES, years=years)
    for i, x in enumerate(NAMES[:4]):
        R.add(f"{lab}_{x}", b[i], se[i])
        rows.append((lab, x[4:], b[i], se[i]))
T = pd.DataFrame(rows, columns=["series", "band", "warming", "se"])
T.to_csv(RESULTS / "figure_S5_data.csv", index=False)
R.save()

plt = base(9)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
fig.subplots_adjust(wspace=0.08)
left = (
    ("stations", BLUE, "o", "This year's centers"),
    ("stations_next_year", MUTED, "s", "Next year's centers (placebo)"),
)
right = (("prism_2008_24", BLUE, "o", "2008–2024"), ("prism_2017_24", ORANGE, "D", "2017–2024"))
for a, series, title in ((ax[0], left, "a  Weather stations"), (ax[1], right, "b  PRISM, all Valley farmland")):
    a.axhline(0, color="#999999", lw=0.8)
    a.set_title(title, loc="left", fontsize=10, fontweight="bold")
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for j, (key, color, marker, lab) in enumerate(series):
        e = T[T.series == key].set_index("band").reindex([f"{p}-{q}" for p, q in BANDS])
        a.errorbar(
            np.arange(4) + (j - 0.5) * 0.2, e.warming, m.CI * e.se, fmt=marker, color=color, ms=6.5, lw=1.6, label=lab
        )
    a.set_xticks(range(4))
    a.set_xticklabels([f"{p}–{q} km" for p, q in BANDS])
    a.set_xlabel("Distance to nearest idling center")
    a.legend(frameon=False, loc="upper right", fontsize=8.5)
    a.tick_params(length=0)
ax[0].set_ylabel("Summer daily maximum vs. >50 km away (°C)")
save(fig, "figure_S5")
