"""Station and grid idle shares from the yearly 30 m maps in data/idle_maps.

usage: python data_preparation/04_idle_share_from_maps.py [--check]

Map codes: 0 no clear view, 1 green in summer, 2 idle; +10 if the Cropland Data Layer says
developed that year, +20 if it says orchard or vineyard; 255 outside mapped cropland.

Irrigated land = green in at least three of the 17 summers. Pixels called developed in three
or more years are removed. With --check nothing is written; the results are compared with the
tables already in data/.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvidle.paths import DATA, MAPS, YEARS

RADII = (5, 10, 15, 20, 25)
RINGS = [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 15)]
BASES = (1, 2, 3, 5, 9)
HALF = 834  # half-width of the station window in 30 m pixels (25 km)
AXIS = np.arange(-HALF, HALF + 1) * 0.03
DIST2 = AXIS[:, None] ** 2 + AXIS[None] ** 2
BEARING = np.arctan2(AXIS[None], -AXIS[:, None])


def window(x, y):
    stack = []
    for year in YEARS:
        with rasterio.open(MAPS / f"idle_{year}.tif") as d:
            r, c = d.index(x, y)
            w = Window(c - HALF, r - HALF, 2 * HALF + 1, 2 * HALF + 1)
            stack.append(d.read(1, window=w, boundless=True, fill_value=255))
    return np.stack(stack)


def ratio(a, b):
    return a / max(b, 1)


def station(args):
    i, x, y, wind = args
    V = window(x, y)
    mapped = V[0] != 255
    town = ((V != 255) & (V // 10 == 1)).sum(0) >= 3
    green = (V != 255) & (V % 10 == 1)
    k = green.sum(0)
    base = mapped & (k >= 3)
    upwind = np.cos(BEARING - np.deg2rad(wind)) >= np.cos(np.pi / 4)
    shares, defs, rings, sectors = [], [], [], []
    for R in RADII:
        disk = DIST2 <= R * R
        ok, ok_all = base & ~town & disk, mapped & ~town & disk
        W, W_all, u = V[:, ok], V[:, ok_all], upwind[ok]
        for j, year in enumerate(YEARS):
            seen, idle, tree = W[j] % 10 != 0, W[j] % 10 == 2, W[j] // 10 == 2
            seen_all, idle_all = W_all[j] % 10 != 0, W_all[j] % 10 == 2
            up = seen & u
            shares.append(
                (
                    i,
                    year,
                    R,
                    ratio(idle.sum(), seen.sum()),
                    ratio((idle & ~tree).sum(), seen.sum()),
                    (idle & u).sum() / up.sum() if up.sum() > 500 else np.nan,
                    ok.sum() / disk.sum(),
                    ok_all.sum() / disk.sum(),
                    ratio(idle_all.sum(), seen_all.sum()),
                )
            )
    # other definitions of irrigated land, 15 km
    ok = mapped & ~town & (DIST2 <= 225)
    W, G, n = V[:, ok], green[:, ok], k[ok]
    for j, year in enumerate(YEARS):
        seen = W[j] % 10 != 0
        row = [i, year]
        for N in BASES:
            b = (n >= N) & seen
            row.append(ratio((b & ~G[j]).sum(), b.sum()))
        b = (n - G[j] >= 3) & seen  # base from the other 16 summers
        defs.append(row + [ratio((b & ~G[j]).sum(), b.sum())])
    # idle land as a share of all land in rings
    D = np.sqrt(DIST2)
    idle = (V % 10 == 2) & base & ~town & (V != 255)
    ring = np.array([idle[:, ((D > a) if a else (D >= 0)) & (D <= b)].mean(1) for a, b in RINGS]).T
    rings = [(i, year, *ring[j]) for j, year in enumerate(YEARS)]
    # idle share in 16 directions, for the daily wind test
    for R in (15, 25):
        for s in range(16):
            q = base & ~town & (D <= R) & (np.cos(BEARING - s * np.pi / 8) >= np.cos(np.pi / 4))
            if q.sum() < 0.1 * np.pi * R**2 / 4 / 0.0009:
                continue
            Z = V[:, q]
            sectors += [
                (i, R, s, year, ratio((Z[j] % 10 == 2).sum(), (Z[j] % 10 != 0).sum())) for j, year in enumerate(YEARS)
            ]
    return shares, defs, rings, sectors


def green_count(years):
    n = 0
    for y in years:
        a = rasterio.open(MAPS / f"idle_{y}.tif").read(1)
        n = n + ((a != 255) & (a % 10 == 1)).astype("uint8")
    return n


def grid_year(args):
    """Pixels per 990 m cell that are irrigated land with a clear view, and that are idle."""
    year, base_file = args
    a = rasterio.open(MAPS / f"idle_{year}.tif").read(1)
    kept_before = (a != 255).sum()
    a[~np.load(base_file, mmap_mode="r")] = 255
    h, w = a.shape[0] // 33, a.shape[1] // 33
    kept = (a != 255).sum()
    a = a[: h * 33, : w * 33]
    cell = lambda m: m.reshape(h, 33, w, 33).sum((1, 3), dtype="int32")
    use = (a != 255) & (a // 10 != 1)
    return cell(use & (a % 10 != 0)), cell(use & (a % 10 == 2)), kept / kept_before


if __name__ == "__main__":
    check = "--check" in sys.argv
    s = pd.read_csv(DATA / "stations.csv")
    crs = rasterio.open(MAPS / "idle_2015.tif").crs
    X, Y = transform("EPSG:4326", crs, s.lon.tolist(), s.lat.tolist())
    with ProcessPoolExecutor(5) as p:
        jobs = p.map(station, zip(s.id, X, Y, s.wind_from_deg))
        counts = [p.submit(green_count, YEARS[k::3]) for k in range(3)]
        out = list(jobs)
        base = sum(c.result() for c in counts) >= 3
    tmp = DATA / "_base.npy"
    np.save(tmp, base)
    with ProcessPoolExecutor(4) as p:
        cells = list(p.map(grid_year, [(y, tmp) for y in YEARS]))
    tmp.unlink()
    frame = lambda k, cols: pd.DataFrame([r for o in out for r in o[k]], columns=cols)
    a = frame(0, "id year radius idle idle_orch idle_up irrshare cropshare idle_all_cropland".split())
    main = a[(a.radius == 15) & (a.cropshare > 0.2)]
    tables = {
        "idle_share_by_station.csv": a.drop(columns="idle_all_cropland"),
        "idle_share_all_cropland.csv": main[["id", "year", "idle_all_cropland"]],
        "idle_share_by_base_definition.csv": frame(1, ["id", "year"] + [f"n{n}" for n in BASES] + ["other3"]),
        "idle_rings_by_station.csv": frame(2, ["id", "year"] + [f"r{u}-{v}" for u, v in RINGS]),
        "idle_share_by_direction.csv.gz": frame(3, "id radius sector year idle".split()),
    }
    print(f"irrigated land is {np.mean([c[2] for c in cells]):.1%} of mapped cropland")
    crop, idle = np.stack([c[0] for c in cells]), np.stack([c[1] for c in cells])
    z = dict(np.load(DATA / "grid_1km.npz"))
    pick = lambda q: q.reshape(len(YEARS), -1)[:, z["cell"]].astype("uint16")
    same = (pick(crop) == z["crop_pixels"]).all() and (pick(idle) == z["idle_pixels"]).all()
    print("990 m grid identical to data/grid_1km.npz:", bool(same))
    for f, t in tables.items():
        if check:
            old = pd.read_csv(DATA / f)
            keys = [c for c in ("id", "year", "radius", "sector") if c in old and c in t]
            j = old.merge(t, on=keys, suffixes=("", "_new"))
            v = [c for c in t if c not in keys]
            gap = max((j[c] - j[c + "_new"]).abs().max() for c in v)
            print(f"{f}: {len(old)} rows in data, {len(j)} matched, largest difference {gap:.2g}")
        else:
            t.to_csv(DATA / f, index=False)
    if not check:
        z["crop_pixels"], z["idle_pixels"] = pick(crop), pick(idle)
        np.savez_compressed(DATA / "grid_1km.npz", **z)
