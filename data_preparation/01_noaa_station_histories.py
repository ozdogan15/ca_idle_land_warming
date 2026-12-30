"""List documented changes at NOAA stations from the Historical Observing Metadata Repository.

usage: python data_preparation/01_noaa_station_histories.py OUTPUT.csv

Prints moves, thermometer changes and changes of reading time since November 2007 for the
43 NOAA stations. The 20 changes used in the paper (data/noaa_station_changes.csv) were
selected by reading this list before any slope was computed: a moved thermometer, a new type
of thermometer, or a reading time shifted by several hours.
"""

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle.model import model_stations  # noqa: E402

URL = "https://www.ncei.noaa.gov/access/homr/services/station/search?qid=GHCND:{}&date=all"
rows = []


def add(station, date, kind, text):
    if str(date)[:4].isdigit() and str(date) >= "2007-11":
        rows.append((station, str(date)[:10], kind, re.sub(r"\s+", " ", str(text))[:170]))


for i in model_stations().query("net == 'noaa'").id:
    with urllib.request.urlopen(URL.format(i), timeout=60) as r:
        found = json.load(r)["stationCollection"]["stations"]
    for s in found:
        if not any(x["idType"] == "GHCND" and x["id"] == i for x in s.get("identifiers", [])):
            continue
        for x in s.get("relocations", []):
            add(i, x["date"], "move", x["relocation"])
        for x in s.get("updates", []):
            if "MOVE" in x.get("description", "").upper():
                add(i, x["effectiveDate"], "move note", x["description"])
        for x in s.get("remarks", []):
            add(i, x["date"]["beginDate"], "remark", x["remark"])
        elements = [x for x in s.get("elements", []) if "TEMP" in x.get("element", "")]
        before = {}
        for x in sorted(elements, key=lambda x: (x.get("dataProgram", ""), x["date"]["beginDate"])):
            e = x.get("equipment") or {}
            e = e if isinstance(e, dict) else e[0]
            k = (x.get("dataProgram"), x["element"])
            now = (e.get("equipment"), x.get("observationTime"), e.get("equipmentAzimuth"), e.get("equipmentDistance"))
            for label, a, b in zip(("thermometer", "reading time", "bearing", "distance"), before.get(k, now), now):
                if a != b:
                    add(i, x["date"]["beginDate"], label, f"{a} -> {b} ({k[0]})")
            before[k] = now
    time.sleep(0.5)
t = pd.DataFrame(rows, columns=["id", "date", "kind", "text"]).drop_duplicates().sort_values(["id", "date", "kind"])
t.to_csv(sys.argv[1], index=False)
print(len(t), "entries at", t.id.nunique(), "stations")
