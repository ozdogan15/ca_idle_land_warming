"""Download the CIMIS station data used in the paper.

usage: CIMIS_KEY=... python data_preparation/01_download_cimis.py RAW_FOLDER [--test]

A free key comes with an account at https://et.water.ca.gov. It is read from the environment
variable CIMIS_KEY and sent as a request header; do not write it into any file here.
The script writes stations_cimis_raw.csv, cimis_daily/, cimis_winter/ and cimis_hourly/ into
RAW_FOLDER, skips files that already exist, and keeps every request below the API limit of
1,750 records. --test asks for two days at one station and writes nothing.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

API = "https://et.water.ca.gov/StationWeb/"
DAILY = "day-air-tmp-max,day-air-tmp-min,day-air-tmp-avg,day-vap-pres-avg,day-wind-spd-avg,day-asce-eto,day-sol-rad-avg"


def get(path, **query):
    url = API + path + ("?" + urllib.parse.urlencode(query, safe=",") if query else "")
    key = os.environ.get("CIMIS_KEY") or sys.exit("Set the environment variable CIMIS_KEY first.")
    request = urllib.request.Request(url, headers={"Accept": "application/json", "Ocp-Apim-Subscription-Key": key})
    for k in range(5):
        try:
            with urllib.request.urlopen(request, timeout=90) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                sys.exit(f"CIMIS answered {e.code} for {path}")
        except (OSError, ValueError):
            pass
        time.sleep(5 * 2**k)
    sys.exit(f"CIMIS did not answer for {path}")


def records(answer):
    return [r for p in answer["Data"]["Providers"] for r in p["Records"]]


def data(stations, start, end, items, hourly=False):
    return records(
        get(
            "GetDataByStationNumber",
            isHourly=str(hourly).lower(),
            stationNbrs=",".join(map(str, stations)),
            startDate=start,
            endDate=end,
            dataItems=items,
            unitOfMeasure="M",
        )
    )


def daily_table(rows):
    out = []
    for r in rows:
        o = {"id": int(r["Station"]), "date": r["Date"]}
        for k, v in r.items():
            if isinstance(v, dict):
                o[k], o[k + "_qc"] = v.get("Value"), (v.get("Qc") or "").strip()
        out.append(o)
    return pd.DataFrame(out)


def hourly_table(rows):
    cell = lambda r, k: ((r.get(k) or {}).get("Value"), ((r.get(k) or {}).get("Qc") or "").strip())
    names = ("HlyAirTmp", "HlyVapPres", "HlyWindSpd")
    out = [[r["Station"], r["Date"], r["Hour"], *[x for k in names for x in cell(r, k)]] for r in rows]
    return pd.DataFrame(out, columns=["id", "date", "hour", "t", "tq", "e", "eq", "w", "wq"])


def save(table, path):
    part = path.with_suffix(".part")
    table.to_csv(part, index=False)
    part.replace(path)


def run(jobs):
    """Three requests at a time; finished files are skipped."""
    jobs = [j for j in jobs if not j[0].exists()]
    print(len(jobs), "requests", flush=True)
    with ThreadPoolExecutor(3) as p:
        list(p.map(lambda j: save(j[1](data(*j[2])), j[0]), jobs))


if __name__ == "__main__":
    if "--test" in sys.argv:
        print(daily_table(data([2], "2015-07-01", "2015-07-02", DAILY)).T)
        sys.exit()
    raw = Path(sys.argv[1])
    for f in ("cimis_daily", "cimis_winter", "cimis_hourly"):
        (raw / f).mkdir(parents=True, exist_ok=True)

    s = pd.DataFrame(get("GetAllStations")["Stations"])
    degrees = lambda x: float(str(x).split("/")[-1])  # "36º20'10N / 36.336222"
    s = pd.DataFrame(
        {
            "n": s.StationNbr.astype(int),
            "name": s.Name,
            "lat": s.HmsLatitude.map(degrees),
            "lon": s.HmsLongitude.map(degrees),
            "elev_ft": pd.to_numeric(s.Elevation),
            "start": pd.to_datetime(s.ConnectDate),
            "end": pd.to_datetime(s.DisconnectDate),
        }
    )
    s = s[s.lat.between(34.8, 40.8) & s.lon.between(-122.6, -118.5) & (s.elev_ft < 660)]
    s = s[(s.start < "2015-06-01") & (s.end > "2011-08-31")].reset_index(drop=True)
    s["id"] = s.n.map("CIMIS{:03d}".format)
    save(s, raw / "stations_cimis_raw.csv")
    split = lambda a, k: [a[i : i + k] for i in range(0, len(a), k)]

    jobs = []
    for y in range(2008, 2025):  # 8 stations x 214 days
        active = s.n[(s.start <= f"{y}-06-01") & (s.end >= f"{y}-08-31")].tolist()
        for g in split(active, 8):
            f = raw / "cimis_daily" / f"{y}_{'-'.join(map(str, g))}.csv"
            jobs.append((f, daily_table, (g, f"{y}-04-01", f"{y}-10-31", DAILY)))
        for g in split(active, 3):  # 3 stations x 23 days x 24 hours
            for k in range(4):
                a = pd.Timestamp(y, 6, 1) + pd.Timedelta(days=23 * k)
                b = a + pd.Timedelta(days=22)
                f = raw / "cimis_hourly" / f"{y}_{'-'.join(map(str, g))}_{k}.csv"
                items = "hly-air-tmp,hly-vap-pres,hly-wind-spd"
                jobs.append((f, hourly_table, (g, str(a.date()), str(b.date()), items, True)))
    for y in range(2007, 2025):  # winters, 11 stations x 152 days
        active = s.n[(s.start <= f"{y + 1}-01-15") & (s.end >= f"{y}-12-15")].tolist()
        for g in split(active, 11):
            f = raw / "cimis_winter" / f"{y}_{'-'.join(map(str, g))}.csv"
            jobs.append((f, daily_table, (g, f"{y}-11-01", f"{y + 1}-03-31", "day-air-tmp-max,day-air-tmp-min")))
    run(jobs)
