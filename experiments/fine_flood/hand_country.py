"""
HAND, elevation, slope and upstream area for one country or island-group unit (Cambodia, Vietnam, Thailand; stage 3: MMR, MYS, PHL, TLS and IDN_SUM, IDN_KAL, IDN_SUL, IDN_JAV, IDN_PAP, boxes in country_boxes.json) from the Copernicus DEM GLO-30.
Same method as ``hand.py`` (Laos): 3 arcsecond average, pyflwdir depression filling and D8, stream = 10 km2 upstream,
HAND along the flow path, then averaged onto the 250 m lattice of the Global Flood Database footprint grid (the Laos grid
extended: same pixel size and corner offsets, so pixels line up across countries). Box from GADM (``country_boxes.json``)
with a 0.2 degree margin. Memory: about 40 bytes per 3 arcsecond cell; run under a cap, one country at a time:
``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi exec -s pyflwdir -s rasterio -s numpy -s scipy -s numba -s geopandas python -I experiments/fine_flood/hand_country.py KHM``
Output: data/processed/fine_flood/<iso>_terrain_250m.npz (derived terrain only, gitignored).
"""

import json
import math
import sys

from pathlib import Path

import numpy as np
import pyflwdir
import rasterio

from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

DIRS = [
    Path("data/raw/fine_flood/cop30"),
    Path("data/raw/fine_flood/cop30_sea3"),
    Path("data/raw/fine_flood/cop30_stage3"),
    Path("data/raw/fine_flood/cop30_nafr"),
    Path("data/raw/fine_flood/cop30_outlook"),
]
STREAM_KM2 = 10.0
COARSE = (
    3 / 3600 * (int(sys.argv[2]) if len(sys.argv) > 2 else 1)
)  # optional 2nd argument: 2 = 6 arcsecond (~185 m) for the big countries (3 arcsecond needs more than 7 GB)
GFD_STEP = 0.002245788
LAT0 = 22.5 + 0.754 * GFD_STEP  # lattice rows: LAT0 - j * step
LON0 = 100.0 - 0.204 * GFD_STEP  # lattice columns: LON0 + i * step


def main(iso: str) -> None:
    west, south, east, north = json.load(open("data/processed/fine_flood/country_boxes.json"))[iso]
    box = (west - 0.2, south - 0.2, east + 0.2, north + 0.2)
    names = {p.name: p for d in DIRS for p in d.glob("*.tif")}
    tiles = []
    for lat in range(math.floor(box[1]), math.ceil(box[3])):
        for lon in range(math.floor(box[0]), math.ceil(box[2])):
            name = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}.tif"
            if name in names:
                tiles.append(names[name])
    print(iso, len(tiles), "tiles", flush=True)
    width, height = round((box[2] - box[0]) / COARSE), round((box[3] - box[1]) / COARSE)
    transform = Affine(COARSE, 0, box[0], 0, -COARSE, box[3])
    dem = np.full((height, width), np.nan, dtype="float32")
    for path in tiles:
        with rasterio.open(path) as src:
            band = src.read(1, masked=True).astype("float32").filled(np.nan)
            reproject(
                band,
                dem,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=src.crs,
                resampling=Resampling.average,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                init_dest_nodata=False,
            )
        del band
    print("dem", dem.shape, "share valid", float(np.isfinite(dem).mean()), flush=True)
    valid = np.isfinite(dem)
    filled = np.where(valid, dem, -9999.0).astype("float32")
    flw = pyflwdir.from_dem(filled, nodata=-9999.0, transform=transform, latlon=True, outlets="edge")
    upa = flw.upstream_area(unit="km2").astype("float32")
    hand = flw.hand(drain=upa >= STREAM_KM2, elevtn=filled)
    hand = np.where(valid, hand, np.nan).astype("float32")
    del flw, filled
    lat = box[3] - (np.arange(height) + 0.5) * COARSE
    dy = COARSE * 111_320.0
    dx = (COARSE * 111_320.0 * np.cos(np.radians(lat)))[:, None]
    gy, gx = np.gradient(dem, axis=0) / dy, np.gradient(dem, axis=1) / dx
    slope = np.degrees(np.arctan(np.hypot(gy, gx))).astype("float32")
    del gy, gx
    # 250 m lattice window covering the box
    j0, i0 = math.floor((LAT0 - box[3]) / GFD_STEP), math.floor((box[0] - LON0) / GFD_STEP)
    ny, nx = math.ceil((box[3] - box[1]) / GFD_STEP) + 2, math.ceil((box[2] - box[0]) / GFD_STEP) + 2
    origin = (LON0 + i0 * GFD_STEP, LAT0 - j0 * GFD_STEP)
    target = Affine(GFD_STEP, 0, origin[0], 0, -GFD_STEP, origin[1])
    layers = {}
    for name, field, how in [
        ("hand_m", hand, Resampling.average),
        ("elevation_m", dem, Resampling.average),
        ("slope_deg", slope, Resampling.average),
        ("upstream_km2", upa, Resampling.max),
    ]:
        out = np.full((ny, nx), np.nan, dtype="float32")
        reproject(
            field,
            out,
            src_transform=transform,
            src_crs="EPSG:4326",
            dst_transform=target,
            dst_crs="EPSG:4326",
            resampling=how,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        layers[name] = out
    out_path = Path(f"data/processed/fine_flood/{iso.lower()}_terrain_250m.npz")
    np.savez_compressed(out_path, origin=np.array(origin), step=GFD_STEP, stream_km2=STREAM_KM2, **layers)
    print(
        "saved",
        out_path,
        {k: (round(float(np.nanmedian(v)), 2), round(float(np.nanmax(v)), 1)) for k, v in layers.items()},
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
