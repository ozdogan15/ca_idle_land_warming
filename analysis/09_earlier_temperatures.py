"""Placebo test: idling of 2008-2024 against temperatures 14 to 20 years earlier. Table S2."""

import _path  # noqa: F401
import pandas as pd

from cvidle import model as m
from cvidle.paths import DATA
from cvidle.report import Report

R = Report("09_earlier_temperatures")
T = pd.read_csv(DATA / "station_summer_tmax_1988_2007.csv").rename(columns={"tmax": "early", "year": "early_year"})
s = m.model_stations()[["id", "lat", "lon", "g"]]
share = m.idle_table[(m.idle_table.radius == 15) & (m.idle_table.cropshare > 0.2)][["id", "year", "idle"]]
for offset in range(14, 21):
    d = share.assign(early_year=share.year - offset).merge(T, on=["id", "early_year"]).merge(s, on="id")
    d = d[d.groupby(["g", "year"]).id.transform("count") > 1]
    d = d[d.groupby("id").year.transform("count") > 1].reset_index(drop=True)
    R.fit(f"offset_{offset}", m.fit(d, "early"))
    R.fit(f"offset_{offset}_trends", m.fit(d, "early", trend=True))
R.save()
