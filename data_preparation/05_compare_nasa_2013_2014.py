"""Compare the idle maps with NASA's maps for 2013 and 2014, pixel by pixel (table S1).

usage: python data_preparation/05_compare_nasa_2013_2014.py NASA_FOLDER

The NASA maps were not used for training and are not part of this repository (they can be
requested from Forrest Melton); the result is saved in results/nasa_2013_2014.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle.paths import MAPS, RESULTS, YEARS  # noqa: E402

rows = []
for year, name in ((2013, "Sum20130922_crop_idle_150220.tif.gz"), (2014, "Sum20140922_crop_idle_150220.tif.gz")):
    with rasterio.open(f"/vsigzip/{Path(sys.argv[1]).resolve()}/{name}") as d:
        nasa, t, crs = d.read(1), d.transform, d.crs
    ours = np.full(nasa.shape, 255, "uint8")
    with rasterio.open(MAPS / f"idle_{year}.tif") as d:
        reproject(
            rasterio.band(d, 1), ours, dst_transform=t, dst_crs=crs, resampling=Resampling.nearest, dst_nodata=255
        )
    count = 0
    for y in YEARS:
        with rasterio.open(MAPS / f"idle_{y}.tif") as d:
            a = d.read(1)
            count = count + ((a != 255) & (a % 10 == 1)).astype("uint8")
            source = dict(src_transform=d.transform, src_crs=d.crs)
    irrigated = np.zeros(nasa.shape, "uint8")
    reproject(
        (count >= 3).astype("uint8"), irrigated, dst_transform=t, dst_crs=crs, resampling=Resampling.nearest, **source
    )
    seen = np.isin(nasa, (0, 2)) & (ours != 255) & (ours % 10 != 0)  # 0 cropped, 2 idle in NASA's maps
    for land, use in (("all cropland", seen), ("irrigated land", seen & (irrigated == 1))):
        truth, mapped = nasa[use] == 2, ours[use] % 10 == 2
        scores = dict(agreement=(truth == mapped).mean(), found=mapped[truth].mean(), correct=truth[mapped].mean())
        rows.append(dict(year=year, land=land, pixels=int(use.sum()), **scores))
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
t.to_csv(RESULTS / "nasa_2013_2014.csv", index=False)
