"""Download the NOAA GHCN-Daily records used in the paper (no account needed).

usage: python data_preparation/01_download_noaa.py RAW_FOLDER [--list-only]

Stations: daily maximum temperature, 34.8-40.8 N, 122.6-118.5 W, California, below 200 m,
record starting by 2011 and lasting to 2015 or later. Writes stations_noaa_raw.csv and one
file per station in ghcn_daily/. Existing files are skipped.

NOAA revises this archive, so new downloads can differ slightly from the tables in data/,
which come from files downloaded in December 2026.
"""

import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

META = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
FILES = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/"


failed = []


def fetch(url, path):
    if path.exists():
        return
    for k in range(4):
        try:
            part = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as r:
                part.write_bytes(r.read())
            part.replace(path)
            return
        except OSError as e:
            error = e
            time.sleep(3 * 2**k)
    print("failed:", url, error)
    failed.append(url)


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    (raw / "ghcn_daily").mkdir(parents=True, exist_ok=True)
    for f in ("ghcnd-stations.txt", "ghcnd-inventory.txt"):
        fetch(META + f, raw / f)
    inv = pd.read_fwf(
        raw / "ghcnd-inventory.txt",
        header=None,
        names=["id", "lat", "lon", "element", "first", "last"],
        colspecs=[(0, 11), (12, 20), (21, 30), (31, 35), (36, 40), (41, 45)],
    )
    info = pd.read_fwf(
        raw / "ghcnd-stations.txt",
        header=None,
        names=["id", "elev", "state", "name"],
        colspecs=[(0, 11), (31, 37), (38, 40), (41, 71)],
    )
    s = inv[(inv.element == "TMAX") & inv.lat.between(34.8, 40.8) & inv.lon.between(-122.6, -118.5)].merge(
        info, on="id"
    )
    s = s[(s.state == "CA") & (s.elev < 200) & (s["first"] <= 2011) & (s["last"] >= 2015)]
    s.to_csv(raw / "stations_noaa_raw.csv", index=False)
    print(len(s), "stations")
    if "--list-only" not in sys.argv:
        with ThreadPoolExecutor(4) as p:
            list(p.map(lambda i: fetch(f"{FILES}{i}.csv", raw / "ghcn_daily" / f"{i}.csv"), s.id))
    if failed:
        sys.exit(f"{len(failed)} downloads failed; run the script again.")
