"""
Low Elevation Coastal Zone (LECZ) from the Copernicus GLO-90 DEM: land at or below 10 m (and 5 m) that is connected
to the sea, rolled up to the 30 arc-second GHSL grid.

Method
* Pass 1 (per tile, parallel): mask = elevation <= threshold; label 8-connected pieces; sea pixels = not inside the
  GSHHG high-resolution level-1 land polygons (lakes are not sea). Labels and the sea mask are written to a temp dir.
* Stitch: pieces that touch across tile edges are merged (also across the date line, and between tiles whose pixel
  width differs north of 50 degrees). A piece is "sea connected" if the merged piece contains a sea pixel.
* Pass 2 (per tile): fraction of land pixels in the sea-connected zone, per 30 arc-second cell, plus the country
  (World Bank border polygons) of the cell centre. Output: data/processed/coastal_surge/lecz_cells_<name>.parquet

Heights are EGM2008 (geoid, about mean sea level). Usage:
    pixi run python experiments/coastal_surge/lecz.py test    # Viet Nam, Bangladesh, Netherlands, Laos boxes
    pixi run python experiments/coastal_surge/lecz.py global
"""

import multiprocessing
import sys
import time

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely

from rasterio import features
from rasterio.transform import from_bounds
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEM = Path("data/raw/coastal_surge/cop90")
OUT = Path("data/processed/coastal_surge")
THRESHOLDS = (10.0, 5.0)
LEVEL_THRESHOLDS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)  # water levels for the bathtub (Part 2c)
CALIBRATION_THRESHOLDS = (5.0, 7.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0)
STRUCT = np.ones((3, 3), dtype=bool)
TEST_BOXES = {  # name: lon_min, lat_min, lon_max, lat_max (degrees, generous around each country)
    "VNM": (101, 7, 111, 25),
    "BGD": (87, 19, 94, 28),
    "NLD": (2, 49, 9, 55),
    "LAO": (100, 13, 108, 23),
}


def nm(t: float) -> str:
    """Column suffix of a threshold: 10 -> '10', 2.5 -> '2p5'."""
    return f"{t:g}".replace(".", "p")


def tile_name(lat: int, lon: int) -> str:
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"


_land: gpd.GeoSeries | None = None


def land_polygons() -> gpd.GeoSeries:
    global _land
    if _land is None:
        g = gpd.read_file("data/shapefiles/GSHHS_shp/h/GSHHS_h_L1.shp")
        _land = gpd.GeoSeries(g.geometry.values)
        _land.sindex  # noqa: B018 - build the index once per process
    return _land


def sea_mask(lat: int, lon: int, shape: tuple[int, int]) -> np.ndarray:
    land = land_polygons()
    hits = land.sindex.query(shapely.box(lon, lat, lon + 1, lat + 1), predicate="intersects")
    if len(hits) == 0:
        return np.ones(shape, dtype=bool)
    clipped = [shapely.clip_by_rect(land.iloc[i], lon, lat, lon + 1, lat + 1) for i in hits]
    clipped = [c for c in clipped if not c.is_empty]
    if not clipped:
        return np.ones(shape, dtype=bool)
    transform = from_bounds(lon, lat + 1, lon + 1, lat, shape[1], shape[0])
    on_land = features.rasterize([(c, 1) for c in clipped], out_shape=shape, transform=transform, fill=0, dtype="uint8")
    return on_land == 0


def pass_one(args: tuple[int, int, str]) -> tuple:
    lat, lon, tmp = args
    with rasterio.open(DEM / f"{tile_name(lat, lon)}.tif") as src:
        elevation = src.read(1)
    sea = sea_mask(lat, lon, elevation.shape)
    if _SHARED.get(
        "sea_needs_zero"
    ):  # the coastline is about 200 m coarse: land above 0 m inside a 'sea' polygon is land
        sea &= elevation <= 0.0
    result: dict = {"key": (lat, lon), "shape": elevation.shape}
    labels_all = {}
    for threshold in THRESHOLDS:
        mask = elevation <= threshold
        labels, count = ndimage.label(mask, structure=STRUCT)
        labels = labels.astype(np.int32)
        seeds = np.unique(labels[mask & sea])
        result[threshold] = {
            "count": count,
            "seeds": seeds[seeds > 0],
            "north": labels[0, :].copy(),
            "south": labels[-1, :].copy(),
            "west": labels[:, 0].copy(),
            "east": labels[:, -1].copy(),
        }
        labels_all[f"l{nm(threshold)}"] = labels
    np.savez_compressed(Path(tmp) / f"{tile_name(lat, lon)}.npz", sea=np.packbits(sea), **labels_all)
    return (result,)


def pairs(a: np.ndarray, b: np.ndarray, diagonal: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pairs of touching labels along two edge vectors (offsets of one pixel when the widths agree)."""
    out = []
    if len(a) == len(b):
        shifts = (-1, 0, 1) if diagonal else (0,)
        for s in shifts:
            if s == 0:
                x, y = a, b
            elif s > 0:
                x, y = a[:-s], b[s:]
            else:
                x, y = a[-s:], b[:s]
            out.append((x, y))
    else:  # different pixel counts: match by position along the edge, both ways
        wa, wb = len(a), len(b)
        out.append((a, b[np.minimum((np.arange(wa) + 0.5) / wa * wb, wb - 1).astype(int)]))
        out.append((a[np.minimum((np.arange(wb) + 0.5) / wb * wa, wa - 1).astype(int)], b))
    return out


def stitch(results: dict, threshold: float) -> tuple[dict, np.ndarray]:
    """Offsets of each tile's labels in the global numbering and, per global piece, the sea-connected flag."""
    keys = sorted(results)
    offsets, total = {}, 0
    for key in keys:
        offsets[key] = total
        total += results[key][threshold]["count"]
    src_list, dst_list = [], []

    def add(x: np.ndarray, y: np.ndarray, ox: int, oy: int) -> None:
        keep = (x > 0) & (y > 0)
        src_list.append(x[keep].astype(np.int64) + ox)
        dst_list.append(y[keep].astype(np.int64) + oy)

    def neighbour(lat: int, lon: int) -> tuple[int, int]:
        return lat, ((lon + 180 + 360) % 360) - 180

    for lat, lon in keys:
        me, ox = results[(lat, lon)][threshold], offsets[(lat, lon)]
        east = neighbour(lat, lon + 1)
        south = (lat - 1, lon)
        if east in results:
            nb = results[east][threshold]
            for x, y in pairs(me["east"], nb["west"], True):
                add(x, y, ox, offsets[east])
        if south in results:
            nb = results[south][threshold]
            for x, y in pairs(me["south"], nb["north"], True):
                add(x, y, ox, offsets[south])
        se = (lat - 1, neighbour(lat, lon + 1)[1])
        if se in results:
            nb = results[se][threshold]
            add(me["south"][-1:], nb["north"][:1], ox, offsets[se])
        sw = (lat - 1, neighbour(lat, lon - 1)[1])
        if sw in results:
            nb = results[sw][threshold]
            add(me["south"][:1], nb["north"][-1:], ox, offsets[sw])
    src = np.concatenate(src_list) if src_list else np.array([], dtype=np.int64)
    dst = np.concatenate(dst_list) if dst_list else np.array([], dtype=np.int64)
    n = total + 1  # label 0 is background, shift so global id = offset + label (labels start at 1)
    graph = coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))
    _, component = connected_components(graph, directed=False)
    flag = np.zeros(component.max() + 1, dtype=bool)
    seed_ids = np.concatenate(
        [results[k][threshold]["seeds"].astype(np.int64) + offsets[k] for k in keys] or [np.array([], dtype=np.int64)]
    )
    flag[component[seed_ids]] = True
    return offsets, flag[component]  # sea-connected flag per global piece id


_SHARED: dict = {}  # set before the second pool is forked, so workers inherit it without pickling
_country_cache: dict = {}


def countries() -> gpd.GeoDataFrame:
    if "g" not in _country_cache:
        g = gpd.read_file("data/shapefiles/WB_countries_Admin0_10m/WB_countries_Admin0_10m.shp")[["WB_A3", "geometry"]]
        _country_cache["g"] = g
    return _country_cache["g"]


def pass_two(args: tuple) -> pd.DataFrame:
    lat, lon, tmp = args
    offsets, flags = _SHARED["offsets"], _SHARED["flags"]
    data = np.load(Path(tmp) / f"{tile_name(lat, lon)}.npz")
    shape = data[f"l{nm(THRESHOLDS[0])}"].shape
    sea = np.unpackbits(data["sea"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    land = ~sea
    rows = np.minimum(np.arange(shape[0]) * 120 // shape[0], 119)
    columns = np.minimum(np.arange(shape[1]) * 120 // shape[1], 119)
    cell = (rows[:, None] * 120 + columns[None, :]).ravel()
    land_px = np.bincount(cell, weights=land.ravel(), minlength=14400)
    frame = {"land_px": land_px}
    for threshold in THRESHOLDS:
        key = f"l{nm(threshold)}"
        labels = data[key]
        inside = (labels > 0) & flags[threshold][offsets[threshold][(lat, lon)] + labels] & land
        frame[f"px{nm(threshold)}"] = np.bincount(cell, weights=inside.ravel(), minlength=14400)
        if _SHARED.get("diag"):  # also count sea-connected pixels the coastline marks as sea
            wet = (labels > 0) & flags[threshold][offsets[threshold][(lat, lon)] + labels]
            frame[f"all{nm(threshold)}"] = np.bincount(cell, weights=wet.ravel(), minlength=14400)
    df = pd.DataFrame(frame)
    keep = [f"px{nm(t)}" for t in THRESHOLDS] + ([f"all{nm(t)}" for t in THRESHOLDS] if _SHARED.get("diag") else [])
    df = df[(df[keep] > 0).any(axis=1)].copy()
    index = df.index.to_numpy()
    for threshold in THRESHOLDS:
        df[f"frac{nm(threshold)}"] = df[f"px{nm(threshold)}"] / df.land_px.where(df.land_px > 0)
    # 30 arc-second cell indices on the global GHSL grid (row 0 = 90 N, column 0 = 180 W)
    df["row"] = (89 - lat) * 120 + index // 120
    df["col"] = (lon + 180) * 120 + index % 120
    centre_lon = lon + (index % 120 + 0.5) / 120
    centre_lat = lat + 1 - (index // 120 + 0.5) / 120
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(centre_lon, centre_lat), crs="EPSG:4326")
    cg = countries()
    joined = gpd.sjoin(pts, cg, how="left", predicate="within")
    joined = joined[~joined.index.duplicated()]
    df["iso3"] = joined["WB_A3"].to_numpy()
    extra = ["land_px", *[f"all{nm(t)}" for t in THRESHOLDS]] if _SHARED.get("diag") else []
    return df[["row", "col", *[f"frac{nm(t)}" for t in THRESHOLDS], "iso3", *extra]]


def main(mode: str) -> None:
    global THRESHOLDS
    if mode in ("v2", "levels"):
        _SHARED["sea_needs_zero"] = True
    if mode == "levels":
        THRESHOLDS = LEVEL_THRESHOLDS
    if mode == "diag":
        _SHARED["diag"] = True
    if mode == "calibration":
        THRESHOLDS = CALIBRATION_THRESHOLDS
    tiles = [
        tuple(int(x) for x in line.split())
        for line in Path("experiments/coastal_surge/tiles.txt").read_text().splitlines()
    ]
    tiles = [t for t in tiles if (DEM / f"{tile_name(*t)}.tif").exists()]
    if mode == "test":
        tiles = [t for t in tiles if any(b[0] <= t[1] < b[2] and b[1] <= t[0] < b[3] for b in TEST_BOXES.values())]
    print(len(tiles), "tiles", flush=True)
    tmp = Path("data/raw/coastal_surge/lecz_tmp") / mode
    tmp.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with multiprocessing.get_context("fork").Pool(10) as pool:
        results = {}
        for number, (r,) in enumerate(
            pool.imap_unordered(pass_one, [(a, b, str(tmp)) for a, b in tiles], chunksize=4), 1
        ):
            results[r["key"]] = r
            if number % 500 == 0:
                print("pass 1", number, round(time.time() - start), "s", flush=True)
    print("pass 1 done", round(time.time() - start), "s", flush=True)
    offsets, flags = {}, {}
    for threshold in THRESHOLDS:
        offsets[threshold], flags[threshold] = stitch(results, threshold)
    print("stitched", round(time.time() - start), "s", flush=True)
    _SHARED["offsets"], _SHARED["flags"] = offsets, flags
    jobs = [(a, b, str(tmp)) for a, b in tiles]
    with multiprocessing.get_context("fork").Pool(10) as pool:
        frames = [
            df.assign(lat0=a, lon0=b) for (a, b), df in zip(tiles, pool.imap(pass_two, jobs, chunksize=4), strict=True)
        ]
    out = pd.concat(frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / f"lecz_cells_{mode}.parquet")
    print("cells", len(out), "done", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
