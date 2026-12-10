"""
Terrain layers for the fine-flood test (task 8 Dec b): height above nearest drainage (HAND), elevation, slope and
upstream area from the Copernicus DEM GLO-30 (a surface model: canopy raises it in forest, so HAND is somewhat smoother there than on a
bare-earth model; FABDEM was too slow to download), put on the Global
Flood Database's own 250 m grid over Laos.

The DEM (1 arcsecond, ~30 m) is averaged to 3 arcseconds (~92 m) for the flow-direction step, so the 100 million cells fit
in memory. Flow directions come from pyflwdir (depression filling, then D8), a stream is any cell draining at least
STREAM_KM2 km2, and HAND is the height above the nearest such cell along the flow path. The four layers are then averaged
(upstream area: maximum) onto the 250 m footprint grid. The output holds derived terrain only, in ``data/processed/``
(gitignored); it is not written under ``results/``.

Needs pyflwdir, which is not in the project environment, so run it through a temporary one:
``pixi exec -s pyflwdir -s rasterio -s numpy -s scipy -s numba -s geopandas python -I experiments/fine_flood/hand.py``
Output: data/processed/fine_flood/laos_terrain_250m.npz
"""

import sys

from pathlib import Path

import numpy as np
import pyflwdir
import rasterio

from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

TILES = Path("data/raw/fine_flood/cop30")
OUT = Path("data/processed/fine_flood/laos_terrain_250m.npz")
LAOS_BOX = (100.0, 13.9, 107.7, 22.5)
STREAM_KM2 = 10.0
COARSE = 3 / 3600  # degrees, ~92 m
GFD_STEP = 0.002245788  # the footprint grid's pixel size in degrees
GFD_ORIGIN = (100.0 - 0.204 * GFD_STEP, 22.5 + 0.754 * GFD_STEP)  # upper-left corner of the window read_laos cuts


def main() -> None:
    tiles = sorted(TILES.glob("*.tif"))
    print(len(tiles), "Copernicus DEM tiles", flush=True)
    sources = [rasterio.open(t) for t in tiles]
    west, south, east, north = LAOS_BOX
    # a 0.2 degree margin so rivers entering Laos carry their upstream area
    box = (west - 0.2, south - 0.2, east + 0.2, north + 0.2)
    # average the 1 arcsecond tiles to 3 arcseconds tile by tile, then mosaic (merge's own resampling skips averaging)
    width, height = round((box[2] - box[0]) / COARSE), round((box[3] - box[1]) / COARSE)
    transform = Affine(COARSE, 0, box[0], 0, -COARSE, box[3])
    dem = np.full((height, width), np.nan, dtype="float32")
    for src in sources:
        with src:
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
    print("dem", dem.shape, "share valid", float(np.isfinite(dem).mean()), flush=True)

    valid = np.isfinite(dem)
    filled = np.where(valid, dem, -9999.0).astype("float32")
    flw = pyflwdir.from_dem(filled, nodata=-9999.0, transform=transform, latlon=True, outlets="edge")
    upa = flw.upstream_area(unit="km2")
    hand = flw.hand(drain=upa >= STREAM_KM2, elevtn=filled)
    hand = np.where(valid, hand, np.nan).astype("float32")
    # slope in degrees from the central differences, cell size in metres at each latitude
    lat = box[3] - (np.arange(height) + 0.5) * COARSE
    dy = COARSE * 111_320.0
    dx = (COARSE * 111_320.0 * np.cos(np.radians(lat)))[:, None]
    surface = np.where(valid, dem, np.nan)
    gy, gx = np.gradient(surface, axis=0) / dy, np.gradient(surface, axis=1) / dx
    slope = np.degrees(np.arctan(np.hypot(gy, gx))).astype("float32")

    # the footprint grid: same shape as common.read_laos cuts
    ny = int(round((22.5 - 13.9) / GFD_STEP)) + 2
    nx = int(round((107.7 - 100.0) / GFD_STEP)) + 2
    target = Affine(GFD_STEP, 0, GFD_ORIGIN[0], 0, -GFD_STEP, GFD_ORIGIN[1])
    layers = {}
    for name, field, how in [
        ("hand_m", hand, Resampling.average),
        ("elevation_m", dem, Resampling.average),
        ("slope_deg", slope, Resampling.average),
        ("upstream_km2", upa.astype("float32"), Resampling.max),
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # the 3 arcsecond layers themselves, for the Sentinel-1 test at ~90 m (origin = upper-left corner of the box)
    np.savez_compressed(
        OUT.with_name("laos_terrain_90m.npz"),
        origin=np.array([box[0], box[3]]),
        step=COARSE,
        stream_km2=STREAM_KM2,
        hand_m=hand,
        elevation_m=dem.astype("float32"),
        slope_deg=slope,
        upstream_km2=upa.astype("float32"),
    )
    np.savez_compressed(OUT, origin=np.array(GFD_ORIGIN), step=GFD_STEP, stream_km2=STREAM_KM2, **layers)
    print("saved", OUT, {k: (float(np.nanmedian(v)), float(np.nanmax(v))) for k, v in layers.items()}, flush=True)


if __name__ == "__main__":
    sys.exit(main())
