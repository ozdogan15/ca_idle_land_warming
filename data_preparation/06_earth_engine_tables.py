"""Download the climate, satellite and land-cover tables from Google Earth Engine.

usage: EE_PROJECT=... python data_preparation/06_earth_engine_tables.py [--check] [NAME ...]

NAME is one or more of the functions listed in TABLES (default: all). With --check nothing is
written; new values are compared with the files in data/. Providers revise some products, so
small differences are possible.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle import earth  # noqa: E402
from cvidle.grid import SHAPE, Grid  # noqa: E402
from cvidle.model import idle_table, model_stations  # noqa: E402
from cvidle.paths import DATA  # noqa: E402

YEARS = earth.YEARS
everywhere = pd.read_csv(DATA / "stations.csv")
enough = lambda r: everywhere[everywhere.id.isin(idle_table[r & (idle_table.cropshare > 0.2)].id)]
near = enough(idle_table.radius == 15)
OPENET = "projects/openet/assets/ensemble/conus/gridmet/monthly/v2_0"


def summer(name, year, first="06-01", last="09-01"):
    return ee.ImageCollection(name).filterDate(f"{year}-{first}", f"{year}-{last}")


def never_farmed():
    """Grass or shrub in at least 90% of the Cropland Data Layers of 2008-2024."""
    c = ee.ImageCollection("USDA/NASS/CDL").filterDate("2008-01-01", "2024-12-31").select("cropland")
    return c.map(lambda i: i.eq(152).Or(i.eq(176)).Or(i.eq(171))).mean().gte(0.9)


def by_year(f, workers=8):
    return pd.concat(earth.many(lambda y: f(y).assign(year=y), [(y,) for y in YEARS], workers))


def covariates():
    """Rangeland greenness within 30 km, October-May rain within 25 km, ERA5-Land temperature."""
    s = enough(idle_table.radius > 0)
    land = never_farmed()
    mean = ee.Reducer.mean

    def greenness(y):
        n = lambda a, b: summer("MODIS/061/MOD13Q1", y, a, b).select("NDVI").mean().multiply(1e-4)
        image = n("06-01", "09-01").rename("range_jja").addBands(n("03-01", "06-01").rename("range_mam"))
        return earth.table(image.updateMask(land).reduceRegions(earth.points(ee, s, 30000), mean(), 500, tileScale=4))

    def rain(y):
        image = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET").filterDate(f"{y - 1}-10-01", f"{y}-06-01").select("pr").sum()
        return earth.table(image.reduceRegions(earth.points(ee, s, 25000), mean().setOutputs(["ppt"]), 4000))

    def era(y):
        image = (
            summer("ECMWF/ERA5_LAND/DAILY_AGGR", y)
            .select(["temperature_2m_max", "temperature_2m_min"], ["era_tmax", "era_tmin"])
            .mean()
            .subtract(273.15)
        )
        return earth.table(image.reduceRegions(earth.points(ee, s, 6000), mean(), 5000))

    k = ["id", "year"]
    return by_year(greenness).merge(by_year(rain), on=k, how="outer").merge(by_year(era), on=k, how="outer")


def reference_et():
    def f(y):
        image = summer("IDAHO_EPSCOR/GRIDMET", y).select("eto").sum()
        return earth.table(
            image.reduceRegions(earth.points(ee, near, 15000), ee.Reducer.mean().setOutputs(["eto"]), 4000)
        )

    return by_year(f)


def rangeland_by_month():
    land, p = never_farmed(), earth.points(ee, model_stations(), 30000)

    def f(y, k):
        a = ee.Date.fromYMD(y, k, 1)
        both = ee.ImageCollection("MODIS/061/MOD13Q1").merge(ee.ImageCollection("MODIS/061/MYD13Q1"))
        image = both.filterDate(a, a.advance(1, "month")).select("NDVI").mean().multiply(1e-4).updateMask(land)
        mean = ee.Reducer.mean().setOutputs(["range_ndvi"])
        return earth.table(image.reduceRegions(p, mean, 500, tileScale=4)).assign(year=y, month=k)

    return pd.concat(earth.many(f, [(y, k) for y in YEARS for k in range(4, 11)], 12))


def surroundings():
    """Shares of cropland and developed land around stations, National Land Cover Database 2016."""
    land = ee.Image("USGS/NLCD_RELEASES/2019_REL/NLCD/2016")
    c = land.select("landcover")
    image = c.gte(21).And(c.lte(24)).rename("dev").addBands(c.eq(81).Or(c.eq(82)).rename("crop"))
    image = image.addBands(land.select("impervious").rename("imp"))
    out = None
    for r in (300, 1000, 5000):
        t = earth.table(image.reduceRegions(earth.points(ee, near, r), ee.Reducer.mean(), 30))
        t = t.set_index("id").add_suffix(str(r))
        out = t if out is None else out.join(t)
    return out.reset_index()


def gridded_temperature():
    """Daymet and PRISM at the stations."""
    p = earth.points(ee, near)

    def f(name, prefix, scale):
        def g(y):
            image = summer(name, y).select(["tmax", "tmin"]).mean().rename([f"{prefix}_tmax", f"{prefix}_tmin"])
            return earth.table(image.reduceRegions(p, ee.Reducer.first(), scale))

        return by_year(g)

    a = f("NASA/ORNL/DAYMET_V4", "daymet", 1000)
    return a.merge(f("OREGONSTATE/PRISM/ANd", "prism", 4000), on=["id", "year"], how="outer")


def wind_vector(i):
    a = i.select("th").multiply(np.pi / 180)
    v = i.select("vs")
    return v.multiply(a.sin()).rename("u").addBands(v.multiply(a.cos()).rename("v"))


def stations():
    """Prevailing June-August wind direction, 2008-2024."""
    c = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET").filterDate("2008-01-01", "2025-01-01")
    image = c.filter(ee.Filter.calendarRange(6, 8, "month")).map(wind_vector).mean()
    t = earth.table(image.reduceRegions(earth.points(ee, everywhere), ee.Reducer.first(), 4000))
    t["wind_from_deg"] = np.degrees(np.arctan2(t.u, t.v)) % 360
    return everywhere[["id", "name", "lat", "lon"]].merge(t[["id", "wind_from_deg"]], on="id")


def daily_wind():
    """ERA5-Land wind, 18-23 UTC (11 am to 5 pm Pacific Daylight Time)."""
    p = earth.points(ee, near)
    c = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").select(
        ["u_component_of_wind_10m", "v_component_of_wind_10m"], ["u", "v"]
    )

    def f(y, k):
        first = ee.Date.fromYMD(y, k, 1)

        def day(j):
            d = first.advance(j, "day")
            r = (
                c.filterDate(d.advance(18, "hour"), d.advance(24, "hour"))
                .mean()
                .reduceRegions(p, ee.Reducer.first(), 11132)
            )
            return r.map(lambda x: x.set("date", d.format("YYYY-MM-dd")))

        days = 30 if k == 6 else 31
        return earth.table(ee.FeatureCollection(ee.List.sequence(0, days - 1).map(day)).flatten())

    return pd.concat(earth.many(f, [(y, k) for y in YEARS for k in (6, 7, 8)], 12)).round(5)


def grid():
    """990 m satellite surface temperature, greenness and evapotranspiration, June-August."""
    old = dict(np.load(DATA / "grid_1km.npz"))
    good = lambda i, q: i.select(q).bitwiseAnd(3).lte(1).And(i.select(q).rightShift(6).bitwiseAnd(3).lte(1))

    def lst(i):
        g = lambda q, b, n: i.select(b).updateMask(good(i, q)).multiply(0.02).subtract(273.15).rename(n)
        return g("QC_Day", "LST_Day_1km", "day").addBands(g("QC_Night", "LST_Night_1km", "night"))

    def f(y):
        t = summer("MODIS/061/MYD11A2", y).map(lst)
        t = t.mean().updateMask(t.select("day").count().gte(6))
        n = summer("MODIS/061/MYD13A2", y).select("NDVI").mean().multiply(1e-4).rename("ndvi")
        e = summer(OPENET, y).select("et_ensemble_mad").sum().rename("et")
        return earth.filled(t.addBands(n).addBands(e), SHAPE[1], SHAPE[0], 990)

    r = earth.many(f, [(y,) for y in YEARS], 6)
    for k in ("day", "night", "ndvi", "et"):
        old[k] = np.stack([a[k].ravel()[old["cell"]] for a in r]).astype("float32")
    return old


def monthly():
    """990 m evapotranspiration by month, April-October, and April greenness."""
    cell = np.load(DATA / "grid_1km.npz")["cell"]

    def f(y, k):
        a = ee.Date.fromYMD(y, k, 1)
        b = a.advance(1, "month")
        n = ee.ImageCollection("MODIS/061/MYD13A2").merge(ee.ImageCollection("MODIS/061/MOD13A2"))
        n = n.filterDate(a, b).select("NDVI").mean().multiply(1e-4).rename("ndvi")
        e = ee.ImageCollection(OPENET).filterDate(a, b).select("et_ensemble_mad").sum().rename("et")
        r = earth.filled(n.addBands(e), SHAPE[1], SHAPE[0], 990)
        return [r[v].ravel()[cell].astype("float32") for v in ("et", "ndvi")]

    r = earth.many(f, [(y, k) for y in YEARS for k in range(4, 11)], 8)
    r = np.stack([a[0] for a in r]), np.stack([a[1] for a in r])
    return dict(et=r[0].reshape(17, 7, -1), ndvi_april=r[1].reshape(17, 7, -1)[:, 0])


def prism():
    """PRISM temperature averaged from its 4 km grid to 9 km cells, with elevation."""
    w, h, size = SHAPE[1] // 9, SHAPE[0] // 9, 990 * 9
    native = ee.Image(ee.ImageCollection("OREGONSTATE/PRISM/ANd").first()).select("tmax").projection()

    def f(y):
        image = summer("OREGONSTATE/PRISM/ANd", y).select(["tmax", "tmin"]).mean().setDefaultProjection(native)
        return earth.filled(image.reduceResolution(ee.Reducer.mean(), False, 256), w, h, size)

    r = earth.many(f, [(y,) for y in YEARS])
    valley = ee.FeatureCollection("USGS/WBD/2017/HUC04").filter(ee.Filter.inList("huc4", ["1802", "1803", "1804"]))
    z = ee.Image("USGS/SRTMGL1_003").rename("z").reproject("EPSG:4326", None, 1000).resample("bilinear")
    s = earth.filled(z.addBands(ee.Image(0).toByte().paint(valley, 1).rename("cv")), w, h, size)
    return dict(tmax=np.stack([a["tmax"] for a in r]), tmin=np.stack([a["tmin"] for a in r]), z=s["z"], cv=s["cv"])


def energy():
    """Albedo (MODIS) and radiation, temperature and wind (ERA5-Land) at switching cells."""
    g = Grid()
    j = np.flatnonzero(g.switching())
    s = pd.DataFrame({"id": np.arange(len(j)), "lat": g.lat.ravel()[j], "lon": g.lon.ravel()[j]})
    names = ["albedo", "solar_down", "longwave_down", "air_temperature", "u", "v"]
    bands = [
        "surface_solar_radiation_downwards_sum",
        "surface_thermal_radiation_downwards_sum",
        "temperature_2m",
        "u_component_of_wind_10m",
        "v_component_of_wind_10m",
    ]

    def f(y, part):
        a = summer("MODIS/061/MCD43A3", y).select("Albedo_WSA_shortwave").mean().multiply(0.001)
        image = a.addBands(summer("ECMWF/ERA5_LAND/MONTHLY_AGGR", y).select(bands).mean()).rename(names)
        return earth.table(image.reduceRegions(earth.points(ee, s[s.id % 3 == part]), ee.Reducer.first(), 500)).assign(
            year=y
        )

    t = pd.concat(earth.many(f, [(y, k) for y in YEARS for k in range(3)])).set_index(["year", "id"]).sort_index()
    v = t.reindex(columns=names).values.reshape(17, len(j), 6).transpose(0, 2, 1).astype("float32")
    return dict(cell=j, values=v, names=np.array(names))


TABLES = {
    covariates: "station_covariates.csv",
    reference_et: "station_reference_et.csv",
    rangeland_by_month: "rangeland_greenness_by_month.csv",
    surroundings: "station_surroundings.csv",
    gridded_temperature: "station_gridded_temperature.csv",
    stations: "stations.csv",
    daily_wind: "daily_afternoon_wind.csv.gz",
    grid: "grid_1km.npz",
    monthly: "monthly_1km.npz",
    prism: "prism_9km.npz",
    energy: "surface_energy_inputs.npz",
}


def compare(new, f):
    if f.endswith(".npz"):
        old = np.load(DATA / f)
        pairs = {k: (old[k].astype(float), np.asarray(new[k], float)) for k in old.files if old[k].dtype.kind in "fiu"}
    else:
        old = pd.read_csv(DATA / f)
        keys = [k for k in ("id", "year", "month", "date") if k in old]
        t = old.merge(new, on=keys, suffixes=("", "_new"), how="left")
        pairs = {k: (t[k].values, t[k + "_new"].values) for k in old if k not in keys and old[k].dtype.kind == "f"}
    for k, (a, b) in pairs.items():
        ok = np.isfinite(a) & np.isfinite(b)
        gap = np.abs(a - b)[ok]
        print(
            f"  {f} {k}: n={a.size}, missing in one only {(np.isfinite(a) != np.isfinite(b)).sum()}, "
            f"mean |difference| {gap.mean():.2g}, largest {gap.max():.2g}, standard deviation {a[ok].std():.2g}",
            flush=True,
        )


if __name__ == "__main__":
    ee = earth.start()
    check = "--check" in sys.argv
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")]
    for f, name in TABLES.items():
        if wanted and f.__name__ not in wanted:
            continue
        new = f()
        if check:
            compare(new, name)
        elif name.endswith(".npz"):
            np.savez_compressed(DATA / name, **new)
        else:
            new.to_csv(DATA / name, index=False)
        print(f.__name__, "done", flush=True)
