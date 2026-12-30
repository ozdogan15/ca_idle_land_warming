"""Agreement of the idle classification with reference maps. Text S1, table S1.

usage: python data_preparation/08_map_accuracy.py NASA_CLASSES.csv

NASA_CLASSES.csv has the columns pid, n2011 and n2015 (1 = idle): the classes of the NASA maps
at the points in data/classifier_points.csv. They are not part of this repository and can be
requested from Forrest Melton. The result is saved in results/10_map_accuracy.csv. The
comparison with the NASA 2013 and 2014 maps is in 05_compare_nasa_2013_2014.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle.paths import DATA, MAPS, YEARS  # noqa: E402
from cvidle.report import Report  # noqa: E402

R = Report("10_map_accuracy")
F = ["nd95", "nd50", "nd10", "ndsd", "ndjj", "ndas", "ndmi90", "sw10", "sp90"]
P = pd.read_csv(DATA / "classifier_points.csv", dtype={"state_2014": str, "state_2022": str})
P = P.merge(pd.read_csv(sys.argv[1]), on="pid")
P["block"] = ((P.lat // 0.5) + (P.lon // 0.5)).astype(int) % 2
P = P[P.lat.between(34.8, 40.8) & P.lon.between(-122.8, -118.4)]
S = pd.read_csv(DATA / "classifier_samples.csv.gz").merge(P, on="pid")
year = {y: g.reset_index(drop=True) for y, g in S.groupby("year")}
forest = lambda: RandomForestClassifier(300, min_samples_leaf=5, n_jobs=4, random_state=0)


green = 0
for y in YEARS:
    with rasterio.open(MAPS / f"idle_{y}.tif") as r:
        x = transform("EPSG:4326", r.crs, P.lon.tolist(), P.lat.tolist())
        v = np.array([a[0] for a in r.sample(zip(*x))])
    green = green + ((v != 255) & (v % 10 == 1))
IRRIGATED = set(P.pid[green >= 3])


def agreement(key, pid, truth, mapped):
    t, p = np.asarray(truth, bool), np.asarray(mapped, bool)
    score(key, t, p)
    k = pid.isin(IRRIGATED).values
    score(f"{key}_irrigated", t[k], p[k])


def score(key, t, p):
    R.add(f"{key}_agreement", (t == p).mean(), n=len(t))
    R.add(f"{key}_found", (t & p).sum() / t.sum())
    R.add(f"{key}_correct", (t & p).sum() / p.sum())


for train, test in ((2011, 2015), (2015, 2011)):
    a, b, p = year[train], year[test], np.zeros(len(year[test]))
    for k in (0, 1):  # train and test in different half-degree blocks
        q = (b.block != k).values
        p[q] = forest().fit(a[a.block == k][F], a[a.block == k][f"n{train}"]).predict_proba(b[q][F])[:, 1]
    agreement(f"nasa_{test}", b.pid, b[f"n{test}"] == 1, p > 0.5)


def newer_adjustment(d):
    """Alternative conversion of older-sensor NDVI (Roy et al. 2016), exact for 2008-2012."""
    d, k = d.copy(), 0.9723 / 0.9589
    for v in ("nd95", "nd50", "nd10", "ndjj", "ndas", "sp90"):
        d[v] = np.where(d[v] > -0.99, 0.0235 + k * (d[v] - 0.0229), d[v])
    d["ndsd"] *= k
    return d


def final(change=lambda d: d):
    X = pd.concat([change(year[2011]).assign(t=year[2011].n2011), year[2015].assign(t=year[2015].n2015)])
    return forest().fit(X[F], X.t)


M, other = final(), final(newer_adjustment)
cdl = []
for y, d in year.items():
    mapped = M.predict_proba(d[F])[:, 1] > 0.5
    fallow = d.cdl.isin([61, 131])
    cdl.append(((fallow == mapped).mean(), fallow[mapped].mean()))
    if y in (2014, 2022):
        code = d[f"state_{y}"].astype(str).str.split("|").str[0].str.strip()
        ok = ~code.isin(["U", "UL", "NR", "nan", "**"])
        agreement(f"state_{y}", d.pid[ok], code[ok].isin(["I", "X", "G"]), mapped[ok])
cdl = np.array(cdl)
for i, k in enumerate(("cdl_agreement", "cdl_fallow_among_mapped_idle")):
    R.add(k + "_min", cdl[:, i].min())
    R.add(k + "_max", cdl[:, i].max())
same = [(M.predict(year[y][F]) == other.predict(newer_adjustment(year[y])[F])).mean() for y in range(2008, 2013)]
R.add("largest_change_from_ndvi_adjustment", 1 - min(same))
R.save()
