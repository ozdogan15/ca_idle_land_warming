"""Is a station hotter on days when the wind crosses more idle land? (texts S3, table S10)

usage: python data_preparation/07_daily_wind_test.py RAW_FOLDER

Needs the daily station files, which are not part of this repository; the result is saved in
results/daily_wind_test.csv. Fixed effects: station x wind direction (16), station x year and
region-network x date. Errors are clustered by station. Automatic stations only (CIMIS,
airports, fire weather), since volunteers read thermometers at different hours.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle.paths import DATA, RESULTS  # noqa: E402

RAW = Path(sys.argv[1])
c = pd.concat(map(pd.read_csv, sorted((RAW / "cimis_daily").glob("*.csv"))))
ok = c.DayAirTmpMax_qc.fillna("").str.strip().isin(["", "Y"])
parts = [
    pd.DataFrame(
        {
            "id": c.id.map("CIMIS{:03d}".format),
            "date": pd.to_datetime(c.date),
            "tmax": pd.to_numeric(c.DayAirTmpMax, errors="coerce").where(ok),
        }
    )
]
for f in sorted((RAW / "ghcn_daily").glob("*.csv")):
    d = pd.read_csv(f, low_memory=False)
    if f.name.startswith("USC") or not {"TMAX", "TMIN"} <= set(d):
        continue
    d = d[d.DATE >= "2008"]
    ok = d.TMAX_ATTRIBUTES.fillna("").astype(str).str.split(",").str[1].fillna("").str.strip() == ""
    t = pd.to_numeric(d.TMAX, errors="coerce").where(ok) / 10
    parts.append(pd.DataFrame({"id": d.STATION, "date": pd.to_datetime(d.DATE), "tmax": t}))
T = pd.concat(parts)
T = T[T.date.dt.month.isin([6, 7, 8]) & (T.tmax > 15) & (T.tmax < 52)]
W = pd.read_csv(DATA / "daily_afternoon_wind.csv.gz", parse_dates=["date"])
W["sector"] = np.round((np.degrees(np.arctan2(-W.u, -W.v)) % 360) / 22.5).astype(int) % 16
s = pd.read_csv(DATA / "stations.csv")
D = T.merge(W, on=["id", "date"]).merge(s[["id", "lat"]], on="id")
D["year"] = D.date.dt.year
D["g"] = np.where(D.id.str.startswith("CIMIS"), "c", "n") + (D.lat > 38).astype(int).astype(str)
share = pd.read_csv(DATA / "idle_share_by_direction.csv.gz")


def fit(d):
    """Slope on the idle share upwind; fixed effects removed by repeated demeaning."""
    k = [d.groupby(f).ngroup().values for f in (["id", "sector"], ["id", "year"], ["g", "date"])]
    A = d[["tmax", "idle"]].values.astype(float)
    A -= A.mean(0)
    for _ in range(300):
        before = A
        for c in k:
            A = A - np.column_stack([np.bincount(c, a) for a in A.T])[c] / np.bincount(c)[c][:, None]
        if np.abs(A - before).max() < 1e-6:
            break
    y, x = A.T
    b = x @ y / (x @ x)
    q = np.bincount(d.groupby("id").ngroup().values, x * (y - b * x))
    return b, np.sqrt((q @ q) * len(q) / (len(q) - 1)) / (x @ x), len(d), len(q)


rows = []
for radius in (15, 25):
    for lab, lead in (("same year", 0), ("next year", 1)):
        z = share[share.radius == radius][["id", "sector", "year", "idle"]]
        d = D.merge(z.assign(year=z.year - lead), on=["id", "sector", "year"]).dropna(subset=["idle"])
        rows.append((f"upwind {radius} km, {lab}", *fit(d)))
t = pd.DataFrame(rows, columns=["test", "slope", "se", "days", "stations"])
print(t.round(3).to_string(index=False))
t.to_csv(RESULTS / "daily_wind_test.csv", index=False)
