"""Turn raw CIMIS and NOAA downloads into the station tables in data/.

usage: python data_preparation/02_station_tables.py RAW_FOLDER

RAW_FOLDER is filled by 01_download_cimis.py and 01_download_noaa.py and holds
    cimis_daily/    April-October daily values, 2008-2024
    cimis_winter/   November-March daily maximum and minimum
    cimis_hourly/   June-August hourly temperature, vapor pressure and wind
    ghcn_daily/     one NOAA file per station
    stations_cimis_raw.csv, stations_noaa_raw.csv

Quality control: NOAA values with any quality flag are dropped; CIMIS values are kept if
unflagged or flagged Y (moderately unusual) and dropped otherwise.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle.paths import DATA

RAW = Path(sys.argv[1])
JJA = [6, 7, 8]


def name(i):
    return f"CIMIS{int(i):03d}"


def keep(value, flag, allowed=("", "Y")):
    return pd.to_numeric(value, errors="coerce").where(flag.fillna("").astype(str).str.strip().isin(allowed))


def noaa_flag(d, v):
    return d[v + "_ATTRIBUTES"].fillna("").astype(str).str.split(",").str[1].fillna("").str.strip()


def read_noaa():
    out = []
    for f in sorted((RAW / "ghcn_daily").glob("*.csv")):
        d = pd.read_csv(f, low_memory=False)
        d = d[d.DATE >= "2007-11"]
        if d.empty or "TMAX" not in d:
            continue
        o = pd.DataFrame({"id": d.STATION, "date": pd.to_datetime(d.DATE)})
        for v in ("TMAX", "TMIN"):
            o[v.lower()] = pd.to_numeric(d[v], errors="coerce").where(noaa_flag(d, v) == "") / 10 if v in d else np.nan
        o["name"], o["lat"], o["lon"] = d.NAME.values, d.LATITUDE.values, d.LONGITUDE.values
        o["has_both"] = {"TMAX", "TMIN"} <= set(d)
        out.append(o)
    return pd.concat(out)


def read_cimis(folder):
    d = pd.concat(map(pd.read_csv, sorted((RAW / folder).glob("*.csv"))))
    o = pd.DataFrame({"id": d.id.map(name), "date": pd.to_datetime(d.date)})
    o["tmax"] = keep(d.DayAirTmpMax, d.DayAirTmpMax_qc).values
    o["tmin"] = keep(d.DayAirTmpMin, d.DayAirTmpMin_qc).values
    o["tmax_strict"] = keep(d.DayAirTmpMax, d.DayAirTmpMax_qc, ("",)).values
    if "DayVapPresAvg" in d:
        o["vapor"] = keep(d.DayVapPresAvg, d.DayVapPresAvg_qc).values
    return o


def summer(d, v, need):
    """Mean of the June, July and August means; every month must be nearly complete."""
    d = d.assign(year=d.date.dt.year, month=d.date.dt.month)
    d = d[d.month.isin(JJA)]
    g = d.groupby(["id", "year", "month"])[v].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= g.month.map(need)]
    g = g.groupby(["id", "year"])["mean"].agg(["mean", "count"])
    return g[g["count"] == 3]["mean"].rename(v)


noaa, cimis = read_noaa(), read_cimis("cimis_daily")
n08 = noaa[(noaa.date >= "2008") & noaa.has_both].copy()
info_c = pd.read_csv(RAW / "stations_cimis_raw.csv").set_index("id")[["name", "lat", "lon"]]

# 1. June-August means
q = n08.copy()
for v in ("tmax", "tmin"):
    q[v] = q[v].where(q[v].between(-5, 52))
jja = q[q.date.dt.month.isin(JJA)]
where = jja.groupby("id")[["name", "lat", "lon"]].agg({"name": "first", "lat": "last", "lon": "last"})
base = jja.assign(year=jja.date.dt.year)[["id", "year"]].drop_duplicates().set_index(["id", "year"])
need_noaa, need_cimis = {6: 24, 7: 25, 8: 25}, {6: 24, 7: 24, 8: 24}
A = base.join([summer(q, v, need_noaa) for v in ("tmax", "tmin")]).reset_index().merge(where, on="id")
base = cimis[cimis.date.dt.month.isin(JJA)].assign(year=lambda d: d.date.dt.year)[["id", "year"]].drop_duplicates()
B = base.set_index(["id", "year"]).join([summer(cimis, v, need_cimis) for v in ("tmax", "tmin")]).reset_index()
B = B.merge(info_c, left_on="id", right_index=True)
cols = ["id", "name", "lat", "lon", "year", "tmax", "tmin"]
T = pd.concat([A[cols].sort_values(["id", "year"]), B[cols].sort_values(["id", "year"])])
T.to_csv(DATA / "station_summer_temperature.csv", index=False)
strict = summer(cimis.assign(tmax=cimis.tmax_strict), "tmax", need_cimis).reset_index()
strict.to_csv(DATA / "cimis_summer_tmax_strict_flags.csv", index=False)

# 2. Monthly means, April-October, stations of the main model
from cvidle.model import model_stations  # noqa: E402  (needs the table written above)

used = set(model_stations().id)
daily = pd.concat([cimis[["id", "date", "tmax", "tmin"]], n08[["id", "date", "tmax", "tmin"]]])
m = daily[daily.id.isin(used) & daily.date.dt.month.between(4, 10)]
g = m.groupby(["id", m.date.dt.year.rename("year"), m.date.dt.month.rename("month")])[["tmax", "tmin"]]
g.mean().where(g.count() >= 24).reset_index().to_csv(DATA / "station_month_temperature.csv", index=False)

# 3. Hot days and vapor pressure, summers with at least 83 valid days
h = pd.concat([cimis[["id", "date", "tmax", "vapor"]], n08[["id", "date", "tmax"]]])
h = h[h.date.dt.month.isin(JJA)].assign(year=lambda d: d.date.dt.year)
h["tmax"] = h.tmax.where(h.tmax.between(10, 52))
h["vapor"] = h.vapor.where(h.vapor.between(0.2, 4))
t = h.dropna(subset=["tmax"])
t = t[t.groupby(["id", "year"]).tmax.transform("count") >= 83].groupby(["id", "year"]).tmax
H = pd.DataFrame(
    {
        "hot10": t.apply(lambda a: a.nlargest(10).mean()),
        "hottest": t.max(),
        "days38": t.apply(lambda a: (a >= 38).mean() * 92),
    }
)
both = h.dropna(subset=["vapor", "tmax"]).groupby(["id", "year"]).size()  # days with both measured
e = h.dropna(subset=["vapor"]).groupby(["id", "year"]).vapor.mean()
H = H.join(e[both.reindex(e.index, fill_value=0) >= 83], how="outer").reset_index()
H.to_csv(DATA / "station_hot_days_and_vapor.csv", index=False)

# 4. Hour-of-day means at CIMIS stations (hours ending 1-24, Pacific Standard Time)
h = pd.concat([pd.read_csv(f, keep_default_na=False) for f in sorted((RAW / "cimis_hourly").glob("*.csv"))])
for v, lo, hi in (("t", -5, 52), ("e", 0.1, 4.5), ("w", 0, 20)):
    x = keep(h[v], h[v + "q"])
    h[v] = x.where(x.between(lo, hi))
h["id"], h["hour"], h["date"] = h.id.map(name), h.hour.astype(int) // 100, pd.to_datetime(h.date)
h = h[h.date.dt.month.isin(JJA)].drop_duplicates(["id", "date", "hour"])
h["year"] = h.date.dt.year
g = h.groupby(["id", "year", "hour"])[["t", "e"]]
Q = g.mean().where(g.count() >= 75).rename(columns={"t": "temperature", "e": "vapor"}).reset_index()
Q.to_csv(DATA / "cimis_hour_of_day.csv", index=False)
pd.DataFrame({"mean_summer_wind_2m": [h.w.mean()]}).to_csv(DATA / "cimis_mean_wind.csv", index=False)

# 5. Nights sorted into thirds of each station's own 1-6 am wind
n = h[h.hour.between(1, 6)].groupby(["id", "date"]).agg(wind=("w", "mean"), low=("t", "min"), c=("t", "count"))
n = n.query("c == 6").reset_index().dropna(subset=["wind", "low"])
r = n.groupby("id").wind.rank(pct=True)
n["third"] = np.where(r <= 1 / 3, "calm", np.where(r > 2 / 3, "windy", "middle"))
g = n.groupby(["id", n.date.dt.year.rename("year"), "third"]).low
g.mean().where(g.count() >= 12).unstack("third").reset_index().to_csv(DATA / "cimis_night_low_by_wind.csv", index=False)

# 6. November-March monthly means, used only to search for jumps in the records
w = pd.concat([read_cimis("cimis_winter")[["id", "date", "tmax"]], noaa[["id", "date", "tmax"]]])
w = w[w.date.dt.month.isin([11, 12, 1, 2, 3])]
w["tmax"] = w.tmax.where(w.tmax.between(-10, 40))
g = w.groupby(["id", w.date.dt.to_period("M").rename("month")]).tmax.agg(["mean", "count"])
g["mean"].where(g["count"] >= 20).dropna().rename("tmax").reset_index().to_csv(
    DATA / "winter_month_tmax.csv", index=False
)
noaa_list = pd.read_csv(RAW / "stations_noaa_raw.csv")[["id", "lat", "lon"]]
places = pd.concat([info_c.reset_index()[["id", "lat", "lon"]], noaa_list]).drop_duplicates("id")
places.to_csv(DATA / "winter_stations.csv", index=False)
print("station tables written;", T.id.nunique(), "stations,", len(used), "in the main model")
