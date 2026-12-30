"""Response by month and by hour, and nights. Figures 3 and S4, tables S4 and S5."""

import _path  # noqa: F401
import numpy as np
import pandas as pd

from cvidle import model as m
from cvidle.grid import Grid
from cvidle.paths import DATA, RESULTS
from cvidle.report import Report
from cvidle.style import BLUE, GRID, base, save

R = Report("03_timing")
MONTHS = range(4, 11)
G = Grid()
et = G.monthly()[0]
P, f = G.switching(), G.share
R.add("switching_cells", P.sum())
mean = lambda a, k: np.nanmean(np.nanmean(np.where(k, a, np.nan), 0)[P])
exposure = m.local_exposure()
T = pd.read_csv(DATA / "station_month_temperature.csv")

print("By month, daily maximum; evaporation lost by an idle cell")
rows = []
for k in MONTHS:
    e, t = et[:, k - 4], T[T.month == k]
    lost = mean(e, (f < 0.2) & P) - mean(e, (f > 0.8) & P)
    R.add(f"et_lost_{k}", lost)
    a, b = (m.month_fit(t, "tmax", lead=j, exposure=exposure) for j in (0, 1))
    R.fit(f"month_{k}", a)
    R.fit(f"month_{k}_next_year", b)
    for net in ("cimis", "noaa"):
        R.fit(f"month_{k}_{net}", m.month_fit(t, "tmax", net=net, exposure=exposure))
    rows.append((k, lost, a.b[0], a.se[0], b.b[0], b.se[0]))
M = pd.DataFrame(rows, columns="month et_lost slope se next next_se".split())
M.to_csv(RESULTS / "figure_3_data.csv", index=False)

print("\nTable S5: with rangeland greenness, spring greenness and rainfall")
s = m.model_stations().set_index("id")
Z = T.merge(pd.read_csv(DATA / "rangeland_greenness_by_month.csv"), on=["id", "year", "month"])
Z = Z.merge(pd.read_csv(DATA / "station_covariates.csv")[["id", "year", "range_mam", "ppt"]], on=["id", "year"])
Z = Z.merge(exposure, on=["id", "year"]).dropna(subset=["tmax", "range_ndvi", "range_mam", "ppt", "idle"])
Z["lat"], Z["lon"], Z["g"] = (Z.id.map(s[c]) for c in ("lat", "lon", "g"))
for k in MONTHS:
    d = m.prune(Z[Z.month == k])
    R.fit(f"S5_{k}_rangeland", m.fit(d, xs=["idle", "range_ndvi"]))
    R.fit(f"S5_{k}_all", m.fit(d, xs=["idle", "range_ndvi", "range_mam", "ppt"]))

print("\nNights: idle land within 2 km, same and following year")
for k in (6, 7, 8):
    for j, lab in ((0, "same"), (1, "next_year")):
        R.fit(f"night_2km_{k}_{lab}", m.month_fit(T[T.month == k], "tmin", "near", lead=j, exposure=exposure))
N = pd.read_csv(DATA / "cimis_night_low_by_wind.csv")
N["gap"] = N.calm - N.windy
R.fit("night_calm_minus_windy", m.month_fit(N, "gap", "near", exposure=exposure))

print("\nBy hour at CIMIS stations (hour ending, Pacific Daylight Time)")
H = pd.read_csv(DATA / "cimis_hour_of_day.csv")
rows = []
for h in range(1, 25):
    q, r = H[H.hour == h], [h + 1]
    for v in ("temperature", "vapor"):
        for j, lab in ((0, ""), (1, "_next_year")):
            a = m.month_fit(q, v, lead=j, exposure=exposure)
            R.fit(f"hour_{h + 1}_{v}{lab}", a)
            r += [a.b[0], a.se[0]]
    rows.append(r)
cols = ["hour"] + [f"{v}{a}{b}" for v in ("temperature", "vapor") for a in ("", "_next") for b in ("", "_se")]
H = pd.DataFrame(rows, columns=cols)
H.to_csv(RESULTS / "figure_S4_data.csv", index=False)
R.add("hour_of_peak_temperature", H.hour[H.temperature.idxmax()])
R.add("hour_of_peak_drying", H.hour[H.vapor.idxmin()])
R.save()

# ---- figure 3
plt, x = base(), np.arange(7)
fig, (a, b) = plt.subplots(
    2, 1, figsize=(6.4, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.45], hspace=0.24)
)
a.bar(x, M.et_lost, width=0.56, color="#9dc8f7")
for i, v in enumerate(M.et_lost):
    a.text(i, v + 2.5, f"{v:.0f}", ha="center")
a.set_ylim(0, 120)
a.set_ylabel("mm per month")
a.set_title("a  Evaporation lost when a field is idle", loc="left", fontsize=10.5)
b.axhline(0, color="#999999", lw=0.9)
b.errorbar(x - 0.09, M.slope, m.CI * M.se, fmt="o", color=BLUE, ms=7, lw=1.8, label="This year's idling")
b.errorbar(
    x + 0.13, M.next, m.CI * M.next_se, fmt="s", color="#8a8a8a", ms=5, lw=1.3, label="Next year's idling (placebo)"
)
b.set_ylim(-2, 4.9)
b.set_ylabel("°C per 100 points of irrigated land idle")
b.set_title("b  Daytime warming at weather stations", loc="left", fontsize=10.5)
b.legend(frameon=False, loc="upper left", fontsize=8.8)
b.set_xticks(x)
b.set_xticklabels(["April", "May", "June", "July", "August", "Sept.", "Oct."])
for p in (a, b):
    p.grid(axis="y", color=GRID, lw=0.6)
    p.set_axisbelow(True)
    p.tick_params(length=0)
save(fig, "figure_3")

# ---- figure S4
fig, (a, b) = plt.subplots(2, 1, figsize=(6.6, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.2))
for ax, v in ((a, "temperature"), (b, "vapor")):
    for k, c, ls, lab in (
        ("", BLUE, "-", "This year's idling"),
        ("_next", "#8a8a8a", "--", "Next year's idling (placebo)"),
    ):
        y, e = H[v + k], m.CI * H[v + k + "_se"]
        ax.fill_between(H.hour, y - e, y + e, color=c, alpha=0.14, lw=0)
        ax.plot(H.hour, y, color=c, lw=2, ls=ls, label=lab)
    ax.axhline(0, color="#999999", lw=0.9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlim(2, 25)
a.set_ylabel("°C per 100 points idled")
b.set_ylabel("kPa per 100 points idled")
a.set_title("a  Air temperature", loc="left", fontsize=10.5)
b.set_title("b  Water vapor in the air", loc="left", fontsize=10.5)
a.set_ylim(-3.8, 6.4)
a.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.8)
b.set_xticks(range(3, 25, 3))
b.set_xticklabels(["3 am", "6 am", "9 am", "Noon", "3 pm", "6 pm", "9 pm", "Midnight"])
b.set_xlabel("Hour ending (Pacific Daylight Time)")
save(fig, "figure_S4")
