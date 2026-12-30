"""Small helpers for Google Earth Engine; the project comes from the variable EE_PROJECT."""

import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio

from .paths import MAPS

YEARS = range(2008, 2025)


def start():
    import ee

    project = os.environ.get("EE_PROJECT") or sys.exit("Set the environment variable EE_PROJECT first.")
    ee.Initialize(project=project, opt_url="https://earthengine-highvolume.googleapis.com")
    return ee


def retry(f, tries=5):
    for k in range(tries):
        try:
            return f()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * 2**k)


def many(f, jobs, workers=8):
    with ThreadPoolExecutor(workers) as p:
        return list(p.map(lambda j: retry(lambda: f(*j)), jobs))


def points(ee, s, buffer=None):
    f = [ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]), {"id": r.id}) for r in s.itertuples()]
    c = ee.FeatureCollection(f)
    return c.map(lambda x: x.buffer(buffer)) if buffer else c


def table(collection):
    """Feature properties as a data frame, without geometry."""
    import ee

    clean = collection.map(lambda x: ee.Feature(None, x.toDictionary()))
    return pd.DataFrame([x["properties"] for x in clean.getInfo()["features"]])


def pixels(image, width, height, size, left=None, top=None):
    """Image values on the grid of the idle maps with cells of `size` metres."""
    import ee

    with rasterio.open(MAPS / "idle_2015.tif") as d:
        t, crs = d.transform, d.crs.to_wkt()
    grid = {
        "dimensions": {"width": width, "height": height},
        "crsWkt": crs,
        "affineTransform": {
            "scaleX": size,
            "shearX": 0,
            "translateX": t.c if left is None else left,
            "shearY": 0,
            "scaleY": -size,
            "translateY": t.f if top is None else top,
        },
    }
    a = np.load(io.BytesIO(ee.data.computePixels({"expression": image, "fileFormat": "NPY", "grid": grid})))
    return {n: a[n] for n in a.dtype.names}


def filled(image, *args, **k):
    """As `pixels`, with missing values as NaN."""
    a = pixels(image.unmask(-9999).toFloat(), *args, **k)
    return {n: np.where(v < -9000, np.nan, v) for n, v in a.items()}
