"""Figures 2, S1 and S2. Run after 01, 02 and 04."""

import _path  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import fftconvolve

from cvidle import model as m
from cvidle.grid import Grid, disk
from cvidle.paths import RESULTS
from cvidle.report import Report
from cvidle.style import BLUE, GRID, INK, MUTED, RUST, base, save

R = Report("11_other_figures")

# ---- figure 2: main estimate and checks
r = pd.concat(
    [pd.read_csv(RESULTS / f"{k}.csv") for k in ("01_main_model", "02_other_explanations", "04_station_records")]
)
r = r.set_index("key")
ROWS = [
    ("Main estimate, all stations", "tmax"),
    ("CIMIS network", "cimis"),
    ("NOAA network", "noaa"),
    ("2008–2016", "2008_16"),
    ("2017–2024", "2017_24"),
    ("Split at jumps, all stations", "split_jumps_both"),
    ("Only stations without jumps", "no_jumps"),
    ("+ rangeland greenness", "add_rangeland"),
    ("+ rainfall", "add_rain"),
    ("+ never-idled field greenness*", "add_never_idled_greenness"),
    ("+ greenness of all cropland", "add_all_greenness"),
    ("Idle land upwind only", "upwind_only"),
    ("When idling rises", "idling_rises"),
    ("When idling falls", "idling_falls"),
    ("Hottest 10 days", "hottest_10_days"),
    ("Next year’s idling (placebo)", "next_year"),
    ("Nights (daily minimum)", "tmin"),
]
plt = base(9)
fig, a = plt.subplots(figsize=(7.2, 6))
b, se = r.value["tmax"], r.se["tmax"]
a.axvline(0, color="#999999", lw=0.8)
a.axvspan(b - m.CI * se, b + m.CI * se, color="#cce3fd", alpha=0.45, lw=0)
for i, (label, key) in enumerate(ROWS):
    v, e = r.value[key], r.se[key]
    a.errorbar(v, -i, xerr=m.CI * e, fmt="o", color=MUTED if i >= len(ROWS) - 2 else BLUE, ms=6 if i else 8, lw=1.8)
    a.text(5.35, -i, f"{v:.2f} ± {e:.2f}".replace("-", "−"), va="center", fontsize=8.5)
a.set_yticks([-i for i in range(len(ROWS))])
a.set_yticklabels([k for k, _ in ROWS], color=INK)
a.get_yticklabels()[0].set_fontweight("bold")
a.set_xlim(-2, 5.2)
a.set_xlabel(
    "Warming per 100 points of irrigated land idle within 15 km (°C)\n10 points of idling = one tenth of this. "
    "Bars: 95% range; shaded: main estimate; text: ± standard error"
)
a.grid(axis="x", color=GRID, lw=0.6)
a.set_axisbelow(True)
a.spines["left"].set_visible(False)
a.tick_params(length=0)
save(fig, "figure_2")

# ---- figure S1: maps of idle land
G, k = Grid(), disk(15)
around = lambda x: fftconvolve(x, k, "same")
crop = G.crop.mean(0)
show = (crop > 0.3) & (around(crop) > 0.2 * k.sum())


def share(year):
    j = G.years == year
    return np.where(show, 100 * around(G.idle[j][0]) / np.maximum(around(G.crop[j][0]), 1), np.nan)


blues = LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#9dc8f7", "#338ced", "#0e3d7e"])
both = LinearSegmentedColormap.from_list("d", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#b32425"])
wet, dry = share(2019), share(2022)
fig, ax = plt.subplots(1, 3, figsize=(9.6, 6), sharex=True, sharey=True)
fig.subplots_adjust(wspace=0.06)
label = "Irrigated land idle within 15 km (%)"
panels = (
    (wet, "a  2019, wet year", blues, 0, 80, label),
    (dry, "b  2022, drought year", blues, 0, 80, label),
    (dry - wet, "c  Change, 2019 to 2022", both, -50, 50, "Change (percentage points)"),
)
for a, (v, title, colors, lo, hi, lab) in zip(ax, panels):
    p = a.pcolormesh(
        G.lon, G.lat, np.ma.masked_invalid(v), cmap=colors, vmin=lo, vmax=hi, rasterized=True, shading="auto"
    )
    a.set_title(title, loc="left", fontsize=10, fontweight="bold")
    a.set_aspect(1 / np.cos(np.radians(37.5)))
    a.set_xlim(-122.8, -118.6)
    a.set_ylim(34.8, 40.4)
    c = fig.colorbar(p, ax=a, orientation="horizontal", pad=0.07, fraction=0.035)
    c.set_label(lab, color=MUTED)
    c.outline.set_visible(False)
    a.set_xticks([-122, -120])
    a.set_xticklabels(["122°W", "120°W"])
    a.set_yticks([35, 37, 39])
    a.set_yticklabels(["35°N", "37°N", "39°N"])
    a.axhline(38, color=INK, lw=0.7, ls=":")
s = m.model_stations()
for net, marker in (("cimis", "o"), ("noaa", "^")):
    e = s[s.net == net]
    ax[2].scatter(
        e.lon, e.lat, s=9, marker=marker, facecolor="white", edgecolor=INK, lw=0.6, label=f"{net.upper()} station"
    )
ax[0].text(-118.65, 38.05, "38°N", ha="right", fontsize=7.5, color=MUTED)
ax[2].legend(frameon=False, loc="upper right", fontsize=8, handletextpad=0.2)
save(fig, "figure_S1")

# ---- figure S2: what the regression sees
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for a, net in zip(ax, ("cimis", "noaa")):
    f = m.fit(m.build(net=net))
    x, y = 100 * f.x[:, 0], f.y
    a.axhline(0, color=".7", lw=0.8)
    a.axvline(0, color=".7", lw=0.8)
    a.scatter(x, y, s=8, color=".75", lw=0)
    group = pd.cut(x, [-99, -6, -4, -2, 0, 2, 4, 6, 99], labels=False)
    for i in range(8):
        j = group == i
        if j.sum() > 4:
            a.errorbar(
                x[j].mean(), y[j].mean(), yerr=1.96 * y[j].std() / np.sqrt(j.sum()), fmt="o", color=RUST, capsize=2
            )
    u = np.array([x.min(), x.max()])
    a.plot(u, f.b[0] * u / 100, color=".15")
    a.set_ylim(-2, 2)
    a.set_title(
        f"{net.upper()}: {f.b[0]:.1f} ± {f.se[0]:.1f} °C per 100 points, r = {np.sqrt(f.r2):.2f}",
        loc="left",
        fontsize=10,
    )
    a.set_xlabel("Idle irrigated land within 15 km, departure from\nstation average and region-year (points)")
    R.add(f"figure_S2_outside_panel_{net}", (np.abs(y) > 2).sum())
ax[0].set_ylabel("Summer Tmax, departure from station\naverage and region-year (°C)")
fig.tight_layout()
save(fig, "figure_S2")
R.save()
