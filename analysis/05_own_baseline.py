"""Stations against their own low-idling baseline. Figures 1 and S3, table S3.

Random draws follow fixed seeds, so intervals and p-values repeat exactly.
"""

import _path  # noqa: F401
import numpy as np

from cvidle import baseline as b
from cvidle.report import Report
from cvidle.style import RUST, base, save

R = Report("05_own_baseline")
Y = b.Y


def run(p, X=None, weather="B"):
    D, low = b.above_baseline(p.X if X is None else X, p.T)
    return D, b.temperature_change(p, D, low, weather)


# ---- figure 1: every station-summer
p = b.Panel()
D, A = run(p)
D100, net = 100 * D, p.cimis
rng = np.random.default_rng(1)


def slope(x, y, rows):
    u, v = x[rows].ravel(), y[rows].ravel()
    o = np.isfinite(u) & np.isfinite(v)
    return np.polyfit(u[o], v[o], 1), o.sum()


plt = base()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True, sharey=True)
edges = [-15, 0, 5, 10, 15, 60]
for a, k, lab in ((None, net | ~net, "both"), (ax[0], net, "cimis"), (ax[1], ~net, "noaa")):
    x, y = D100[k], A[k]
    c, n = slope(x, y, np.arange(len(x)))
    se = np.std([slope(x, y, rng.integers(0, len(x), len(x)))[0][0] for _ in range(2000)])
    ok = np.isfinite(x) & np.isfinite(y)
    R.add(f"per_10_points_{lab}", 10 * c[0], 10 * se, n=n, stations=ok.any(1).sum())
    if a is None:
        continue
    a.axhline(0, color="#999999", lw=0.8)
    a.axvline(0, color="#999999", lw=0.8)
    a.scatter(x, y, s=9, color="#bdbdbd", lw=0)
    for lo_x, hi_x in zip(edges[:-1], edges[1:]):
        j = (x >= lo_x) & (x < hi_x) & ok
        s = np.unique(np.where(j)[0])
        B = [np.concatenate([y[i][j[i]] for i in rng.choice(s, len(s))]).mean() for _ in range(1000)]
        lo, hi = np.percentile(B, [2.5, 97.5])
        mean = y[j].mean()
        a.errorbar(x[j].mean(), mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=RUST, ms=6, lw=1.6, zorder=4)
        R.add(f"group_{lab}_{lo_x}_{hi_x}", mean, lo=lo, hi=hi, n=j.sum(), stations=len(s))
    u = np.array([x[ok].min(), x[ok].max()])
    a.plot(u, np.polyval(c, u), color="#222222", lw=1.4, zorder=3)
    name = lab.upper()
    a.set_title(f"{name}: {10 * c[0]:.2f} ± {10 * se:.2f} °C per 10 points", loc="left", fontsize=10)
    a.set_xlabel("Idle irrigated land within 15 km,\npoints above own baseline")
    a.set_ylim(-2.5, 2.5)
    R.add(f"outside_panel_{lab}", (np.abs(y[ok]) > 2.5).sum())
ax[0].set_ylabel("Summer daily maximum relative to\nown baseline, weather removed (°C)")
fig.tight_layout()
save(fig, "figure_1")

# ---- idled summers minus baseline, both networks, all radii and weather corrections
print("\nIdled summers (at least 10 points above baseline) minus baseline")
rng = np.random.default_rng(1)
for v in ("tmax", "tmin"):
    for radius in (5, 15, 25):
        q = b.Panel(v, radius)
        for w in "ABC":
            Dq, Aq = run(q, weather=w)
            e = b.idled_mean(Aq, Dq)
            lo, hi = b.interval(e, rng)
            count = 0
            for _ in range(300):
                Ds, As = run(q, q.X[q.shuffle(rng)], w)
                count += abs(b.idled_mean(As, Ds).mean()) >= abs(e.mean())
            key = f"{v}_{radius}km_{w}"
            R.add(f"idled_{key}", e.mean(), lo=lo, hi=hi, stations=len(e))
            R.add(f"idled_{key}_p", (count + 1) / 301)
R.add("stations_with_baseline", len(p.ids))
y15 = Y == 2015
R.add("idled_2015", np.nanmean(A[D[:, y15][:, 0] >= 0.1][:, y15]), stations=(D[:, y15][:, 0] >= 0.1).sum())
R.add("idled_without_2015", b.idled_mean(A[:, ~y15], D[:, ~y15]).mean())

print("\nBy amount of idling above the baseline, and subsets")
DOSE = ((0.05, 0.1), (0.1, 0.15), (0.15, 0.25), (0.25, 1))
_, A_era = run(p, weather="C")
for w, a in (("B", A), ("C", A_era)):
    for l, h in DOSE:
        e = b.idled_mean(np.where(D < h, a, np.nan), D, l)
        lo, hi = b.interval(e, rng)
        R.add(f"dose_{100 * l:.0f}_{100 * h:.0f}_{w}", e.mean(), lo=lo, hi=hi, stations=len(e))
for lab, k in (("cimis", net), ("noaa", ~net), ("north", p.region == 1), ("south", p.region == 0)):
    e = b.idled_mean(A[k], D[k])
    lo, hi = b.interval(e, rng)
    R.add(f"subset_{lab}", e.mean(), lo=lo, hi=hi, stations=len(e))
for lab, k in (("2008_16", Y < 2017), ("2017_24", Y > 2016), ("without_2015", Y != 2015), ("without_2022", Y != 2022)):
    e = b.idled_mean(A[:, k], D[:, k])
    lo, hi = b.interval(e, rng)
    R.add(f"subset_{lab}", e.mean(), lo=lo, hi=hi, stations=len(e))

print("\nIdled spells between summers of low idling")
s = b.spells(A, D)
for lab, e in (
    ("before_to_during", s[:, 1] - s[:, 0]),
    ("during_to_after", s[:, 2] - s[:, 1]),
    ("effect", b.spell_effect(s)),
):
    lo, hi = b.interval(e, rng)
    R.add(f"spell_{lab}", e.mean(), lo=lo, hi=hi, stations=len(e))
rng, null = np.random.default_rng(2), []
for _ in range(500):
    Ds, As = run(p, p.X[p.shuffle(rng)])
    null.append(b.spell_effect(b.spells(As, Ds)).mean())
R.add("spell_effect_p", (1 + np.sum(np.abs(null) >= abs(e.mean()))) / 501)

print("\nEach network alone (weather from that network only)")
rng, rng_ci = np.random.default_rng(3), np.random.default_rng(1)
for lab in ("noaa", "cimis"):
    for radius in (5, 15, 25):
        q = b.Panel(radius=radius, net=lab)
        for w in "BC":
            Dq, Aq = run(q, weather=w)
            e, d = b.idled_mean(Aq, Dq), b.spell_effect(b.spells(Aq, Dq))
            n1, n2 = [], []
            for _ in range(300):
                Ds, As = run(q, q.X[q.shuffle(rng)], w)
                n1.append(b.idled_mean(As, Ds).mean())
                z = b.spells(As, Ds)
                n2.append(b.spell_effect(z).mean() if len(z) else 0)
            for key, x, null in (("idled", e, n1), ("spell", d, n2)):
                lo, hi = b.interval(x, rng_ci)
                R.add(f"{key}_{lab}_{radius}km_{w}", x.mean(), lo=lo, hi=hi, stations=len(x))
                R.add(f"{key}_{lab}_{radius}km_{w}_p", (1 + np.sum(np.abs(null) >= abs(x.mean()))) / 301)
print("\nSlope of figure 1 with the weather of one network only, estimated again in every resample")
rng = np.random.default_rng(1)
for lab in ("cimis", "noaa"):
    q = b.Panel(net=lab)
    whole = {k: getattr(q, k) for k in ("T", "X", "E", "region")}

    def per_10_points(i):
        for k, v in whole.items():
            setattr(q, k, v[i])
        x, y = run(q)
        return 0.1 * slope(x, y, np.arange(len(x)))[0][0]

    n = len(q.ids)
    value = per_10_points(np.arange(n))
    R.add(f"per_10_points_own_weather_{lab}", value, np.std([per_10_points(rng.integers(0, n, n)) for _ in range(400)]))
R.save()

# ---- figure S3
rng = np.random.default_rng(1)
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
a = ax[0]
a.axhline(0, color=".7", lw=0.8)
for r in s:
    a.plot(range(3), r, color=".8", lw=0.8)
c, mean = np.array([b.interval(s[:, k], rng) for k in range(3)]), s.mean(0)
a.errorbar(range(3), mean, yerr=[mean - c[:, 0], c[:, 1] - mean], fmt="o-", color=RUST, lw=2, capsize=3)
a.set_xticks(range(3), ["Before", "Idled", "After"])
a.set_ylabel("Tmax relative to own baseline,\nregional weather removed (°C)")
a.set_title(f"(a) Same stations through idling ({len(s)} stations)", loc="left", fontsize=9)
a = ax[1]
a.axhline(0, color=".7", lw=0.8)
z = [b.idled_mean(np.where(D < h, A, np.nan), D, l) for l, h in DOSE]
c, mean = np.array([b.interval(q, rng) for q in z]), np.array([q.mean() for q in z])
a.errorbar(range(4), mean, yerr=[mean - c[:, 0], c[:, 1] - mean], fmt="o", color=RUST, capsize=3)
labels = ("5–10", "10–15", "15–25", ">25")
a.set_xticks(range(4), [f"{t}\n(n={len(q)})" for t, q in zip(labels, z)])
a.set_xlabel("Idling above own baseline (points)")
a.set_title("(b) Change by amount of idling", loc="left", fontsize=9)
fig.tight_layout()
save(fig, "figure_S3")
