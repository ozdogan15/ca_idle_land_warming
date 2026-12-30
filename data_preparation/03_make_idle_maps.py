"""Map summer idle land from Landsat in Google Earth Engine.

usage: EE_PROJECT=... python data_preparation/03_make_idle_maps.py STEP NASA_FOLDER OUTPUT_FOLDER

STEP is one of
    sample    draw 4,000 random cropland points and read their Landsat measures
    compare   Earth Engine classifier (100 trees) against scikit-learn (300 trees)
    export    classify every summer and save the maps as Earth Engine assets
    download  mask the assets to mapped cropland and write idle_YYYY.tif

NASA_FOLDER holds material of Melton et al. (2015) that is not part of this repository and can
be requested from Forrest Melton: the summer maps Summer2011_geotiff_13Oct20151.tif and
Summer2015_geotiff_13Oct20151.tif, and nasa_training_classes.csv, the classes of those maps at
the training points (columns pid, n2011, n2015; written by `sample`). Without them, start from
the finished maps in data/idle_maps.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle import earth  # noqa: E402
from cvidle.paths import DATA  # noqa: E402

ee = earth.start()
FEATURES = ["nd95", "nd50", "nd10", "ndsd", "ndjj", "ndas", "ndmi90", "sw10", "sp90"]
FOLDER = f"projects/{ee.data.getProjectConfig()['name'].split('/')[1]}/assets/ca_summer_idle"
WINDOW = [-122.8, 34.8, -118.4, 40.8]
DEVELOPED = [82, 121, 122, 123, 124]
ORCHARD = [66, 67, 68, 69, 70, 71, 72, 74, 75, 76, 77, 204, 210, 211, 212, 215, 217, 218, 220, 223]


def landsat(year, first, last, area):
    """NDVI, NDMI and shortwave infrared of all clear Landsat views in months first..last."""
    start = ee.Date.fromYMD(year, first, 1)
    end = ee.Date.fromYMD(year, last, 1).advance(1, "month")
    old = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
    new = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]

    def prepare(name, bands, newer):
        def f(i):
            clear = i.select("QA_PIXEL").bitwiseAnd(0b11011).eq(0).And(i.select("QA_RADSAT").eq(0))
            s = i.select(bands, ["blue", "green", "red", "nir", "swir1", "swir2"]).multiply(2.75e-5).add(-0.2)
            clear = clear.And(s.reduce(ee.Reducer.min()).gt(0)).And(s.reduce(ee.Reducer.max()).lt(1))
            ndvi = s.normalizedDifference(["nir", "red"]).rename("ndvi")
            if not newer:  # Landsat 5 and 7 to Landsat 8, after Roy et al. (2016)
                ndvi = ndvi.multiply(0.9589).add(0.0029 + 0.02)
            ndmi = s.normalizedDifference(["nir", "swir1"]).rename("ndmi")
            return ndvi.addBands(ndmi).addBands(s.select("swir2")).updateMask(clear).float()

        return ee.ImageCollection(name).filterDate(start, end).filterBounds(area).map(f)

    parts = []
    if year <= 2011:
        parts.append(prepare("LANDSAT/LT05/C02/T1_L2", old, False))
    if year <= 2020:  # later Landsat 7 scenes were taken at a drifting hour
        parts.append(prepare("LANDSAT/LE07/C02/T1_L2", old, False))
    if year >= 2013:
        parts.append(prepare("LANDSAT/LC08/C02/T1_L2", new, True))
    if year >= 2022:
        parts.append(prepare("LANDSAT/LC09/C02/T1_L2", new, True))
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p)
    return ee.ImageCollection(out)


def measures(year, area=None):
    """The nine classifier inputs; -1 where there was no clear view."""
    area = area or ee.Geometry.Rectangle([-123.0, 34.6, -118.2, 41.0], None, False)
    summer = landsat(year, 6, 9, area)
    top = lambda a, b: landsat(year, a, b, area).select("ndvi").reduce(ee.Reducer.percentile([90]))
    n = summer.select("ndvi")
    image = (
        n.reduce(ee.Reducer.percentile([10, 50, 95]))
        .select([0, 1, 2], ["nd10", "nd50", "nd95"])
        .addBands(n.reduce(ee.Reducer.stdDev()).rename("ndsd"))
        .addBands(top(6, 7).rename("ndjj"))
        .addBands(top(8, 9).rename("ndas"))
        .addBands(summer.select("ndmi").reduce(ee.Reducer.percentile([90])).rename("ndmi90"))
        .addBands(summer.select("swir2").reduce(ee.Reducer.percentile([10])).rename("sw10"))
        .addBands(top(3, 5).rename("sp90"))
    )
    return image.select(FEATURES).unmask(-1).float()


def cropland_layer(year):
    c = ee.ImageCollection("USDA/NASS/CDL").filterDate(f"{year}-01-01", f"{year}-12-31")
    return ee.Image(c.select("cropland").first())


def training():
    p = pd.read_csv(DATA / "classifier_points.csv").merge(
        pd.read_csv(Path(sys.argv[2]) / "nasa_training_classes.csv"), on="pid"
    )
    p = p[p.lat.between(34.8, 40.8) & p.lon.between(-122.8, -118.4)]
    s = pd.read_csv(DATA / "classifier_samples.csv.gz").merge(p, on="pid")
    return s, pd.concat([s[s.year == y].assign(t=lambda d: d[f"n{y}"]) for y in (2011, 2015)])


def collection(rows, names):
    make = lambda r: ee.Feature(None, ee.Dictionary.fromLists(names, ee.List(r)))
    return ee.FeatureCollection(ee.List(rows.round(4).values.tolist()).map(make))


def classifier():
    t = training()[1][FEATURES + ["t"]]
    forest = ee.Classifier.smileRandomForest(100, minLeafPopulation=5, seed=0)
    return forest.train(collection(t, FEATURES + ["t"]), "t", FEATURES)


def nasa(folder, year):
    return rasterio.open(Path(folder) / f"Summer{year}_geotiff_13Oct20151.tif")


def sample(folder, out):
    a, b = nasa(folder, 2011), nasa(folder, 2015)
    A, B = a.read(1), b.read(1)
    k = np.sort(np.random.default_rng(42).choice(np.flatnonzero((A != 255) & (B != 255)), 4000, replace=False))
    x, y = rasterio.transform.xy(a.transform, *np.unravel_index(k, A.shape))
    lon, lat = transform(a.crs, "EPSG:4326", x, y)
    p = pd.DataFrame(dict(pid=range(4000), lon=lon, lat=lat, n2011=(A.flat[k] == 2) * 1, n2015=(B.flat[k] == 2) * 1))
    p[["pid", "n2011", "n2015"]].to_csv(out / "nasa_training_classes.csv", index=False)
    p[["pid", "lon", "lat"]].to_csv(out / "classifier_points.csv", index=False)
    p = p.assign(cell=(p.lat // 0.25) * 1000 + p.lon // 0.25).sort_values(["cell", "lat"])

    def part(year, i):
        q = p.iloc[i : i + 25]
        f = [ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"pid": int(r.pid)}) for r in q.itertuples()]
        c = ee.FeatureCollection(f)
        image = measures(year, c.geometry()).addBands(cropland_layer(year).rename("cdl").unmask(0))
        return earth.table(image.reduceRegions(c, ee.Reducer.first(), 30, tileScale=4)).assign(year=year)

    jobs = [(y, i) for y in earth.YEARS for i in range(0, len(p), 25)]
    pd.concat(earth.many(part, jobs, 24)).to_csv(out / "classifier_samples.csv.gz", index=False)


def compare():
    from sklearn.ensemble import RandomForestClassifier

    s, t = training()
    s = s[s.year == 2014].iloc[:1500]
    e = collection(s[FEATURES], FEATURES).classify(classifier()).aggregate_array("classification").getInfo()
    k = RandomForestClassifier(300, min_samples_leaf=5, random_state=0).fit(t[FEATURES], t.t).predict(s[FEATURES])
    print(f"same class at {(np.array(e) == k).mean():.1%} of {len(s)} points")


def export(folder):
    with nasa(folder, 2015) as d:
        crs, t = d.crs.to_wkt(), list(d.transform)[:6]
    valley = ee.FeatureCollection("USGS/WBD/2017/HUC04").filter(ee.Filter.inList("huc4", ["1802", "1803", "1804"]))
    low = ee.Image("USGS/SRTMGL1_003").lt(300)
    ee.data.createAsset({"type": "Folder"}, FOLDER)
    model = classifier()
    for y in earth.YEARS:
        m = measures(y)
        image = m.classify(model).add(1).where(m.select("nd95").lt(0), 0).toByte().rename("idle")
        ee.batch.Export.image.toAsset(
            image.updateMask(low).clipToCollection(valley),
            f"idle_{y}",
            f"{FOLDER}/idle_{y}",
            region=ee.Geometry.Rectangle(WINDOW, None, False),
            crs=crs,
            crsTransform=t,
            maxPixels=1e10,
            pyramidingPolicy={".default": "mode"},
        ).start()
        print(y, "started; follow it in the Earth Engine task list")


def download(folder, out, tile=2048):
    a, b = nasa(folder, 2011), nasa(folder, 2015)
    crop = (a.read(1) != 255) & (b.read(1) != 255)
    t, profile = b.transform, b.profile
    x, y = transform("EPSG:4326", b.crs, [WINDOW[0], WINDOW[2]] * 2, [WINDOW[3]] * 2 + [WINDOW[1]] * 2)
    r0, r1 = max(0, int((t.f - max(y)) / 30)), min(b.height, int((t.f - min(y)) / 30))
    c0, c1 = max(0, int((min(x) - t.c) / 30)), min(b.width, int((max(x) - t.c) / 30))
    tiles = [(r, c) for r in range(r0, r1, tile) for c in range(c0, c1, tile)]
    tiles = [(r, c) for r, c in tiles if crop[r : min(r + tile, r1), c : min(c + tile, c1)].any()]
    profile.update(compress="deflate", tiled=True, blockxsize=512, blockysize=512, nodata=255, driver="GTiff")
    for year in earth.YEARS:
        cdl = cropland_layer(year)
        flag = lambda codes: cdl.remap(codes, [1] * len(codes), 0).unmask(0)
        image = ee.Image(f"{FOLDER}/idle_{year}").unmask(5)
        image = image.add(flag(DEVELOPED).multiply(10)).add(flag(ORCHARD).multiply(20)).toByte()

        def get(r, c):
            h, w = min(tile, r1 - r), min(tile, c1 - c)
            v = earth.pixels(image, w, h, 30, t.c + 30 * c, t.f - 30 * r)
            return r, c, next(iter(v.values()))

        A = np.full(crop.shape, 255, "uint8")
        for r, c, v in earth.many(get, tiles, 16):
            A[r : r + v.shape[0], c : c + v.shape[1]] = v
        A[~crop | (A % 10 == 5)] = 255
        with rasterio.open(out / f"idle_{year}.tif", "w", **profile) as o:
            o.write(A, 1)
        print(year, "written")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "compare":
        compare()
    elif step == "export":
        export(sys.argv[2])
    else:
        destination = Path(sys.argv[3])
        destination.mkdir(parents=True, exist_ok=True)
        {"sample": sample, "download": download}[step](sys.argv[2], destination)
