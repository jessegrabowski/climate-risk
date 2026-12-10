"""
Link test (task 8 Dec e), step 1: one row per (satellite flood event, first-level region) for Laos, Cambodia, Vietnam, Thailand.

For every Global Flood Database v3 footprint whose box touches a country and every ADM1 region of that country the footprint
reaches: the region's observed area (clear views, not permanent water), flooded area, the population inside the flooded
pixels and the region's population. Population is GHS-POP R2023A at 30 arc-seconds (~1 km), epoch nearest to the event year
(2000 to 2015), spread evenly over the footprint's 250 m pixels, so flooded population is a coarse estimate. Rows keep every
region; the model script keeps those with at least MIN_COVER of the region observed.

Usage: ``pixi run python -I experiments/fine_flood/link_table.py [LEVEL]`` (LEVEL 1 by default; 2 gives districts)
Output: data/processed/fine_flood/link_region_events.parquet for ADM1, link_atom_events.parquet for ADM2 (gitignored; derived)
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import rasterio

from exactextract import exact_extract
from exactextract.raster import RasterioRasterSource
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk.data.gadm import load_units_in_country
from climate_risk.data.ghsl import population_raster

OUT = Path("data/processed/fine_flood")
BOXES = {
    "LAO": (100.0, 13.9, 107.7, 22.5),
    "KHM": (102.3, 10.4, 107.7, 14.7),
    "VNM": (102.1, 8.5, 109.5, 23.4),
    "THA": (97.3, 5.6, 105.7, 20.5),
}
EQUAL_AREA = "EPSG:6933"
GHS_STEP = 30 / 3600
LEVEL = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def epoch_of(year: int) -> int:
    return int(min(2015, max(2000, 5 * round(year / 5))))


def main() -> None:
    regions = {}
    for iso in BOXES:
        g = load_units_in_country(iso, LEVEL, c.CACHE).reset_index(drop=True)
        g["area_km2"] = g.to_crs(EQUAL_AREA).area.to_numpy() / 1e6
        regions[iso] = g
    # region population per epoch, and the GHS-POP window of each country per epoch
    region_pop, ghs = {}, {}
    for epoch in (2000, 2005, 2010, 2015):
        with rasterio.open(population_raster(epoch, c.CACHE)) as src:
            for iso, g in regions.items():
                region_pop[(iso, epoch)] = exact_extract(
                    RasterioRasterSource(src), g[["geometry"]], ["sum"], output="pandas"
                )["sum"].to_numpy()
                west, south, east, north = BOXES[iso]
                win = (
                    from_bounds(west - 0.1, south - 0.1, east + 0.1, north + 0.1, transform=src.transform)
                    .round_offsets()
                    .round_lengths()
                )
                ghs[(iso, epoch)] = (
                    np.nan_to_num(src.read(1, window=win).astype("float32"), nan=0.0, neginf=0.0),
                    src.window_transform(win),
                )
        print("epoch", epoch, flush=True)

    rows = []
    files = sorted(c.GFD.glob("DFO_*.tif"))
    for n, path in enumerate(files, 1):
        number, start, end = c.NAME.fullmatch(path.name).groups()
        epoch = epoch_of(int(start[:4]))
        with rasterio.open(path) as src:
            names = list(src.descriptions)
            for iso, box in BOXES.items():
                b = src.bounds
                if b.right <= box[0] or b.left >= box[2] or b.top <= box[1] or b.bottom >= box[3]:
                    continue
                clipped = (max(box[0], b.left), max(box[1], b.bottom), min(box[2], b.right), min(box[3], b.top))
                win = from_bounds(*clipped, transform=src.transform).round_offsets().round_lengths()
                if win.width < 2 or win.height < 2:
                    continue
                transform = src.window_transform(win)
                data = src.read(window=win).astype("float32")
                flooded, views, perm = (data[names.index(k)] for k in ("flooded", "clear_views", "jrc_perm_water"))
                shape = flooded.shape
                g = regions[iso]
                ids = rasterize(
                    [(geom, i + 1) for i, geom in enumerate(g.geometry)],
                    out_shape=shape,
                    transform=transform,
                    fill=0,
                    dtype="int16",
                )
                if not ids.any():
                    continue
                lat = transform.f + (np.arange(shape[0]) + 0.5) * transform.e
                area = ((abs(transform.a) * 111.32) ** 2 * np.cos(np.radians(lat)))[:, None] * np.ones(shape)
                pop_cells, pop_transform = ghs[(iso, epoch)]
                pop = np.zeros(shape, dtype="float32")
                reproject(
                    pop_cells,
                    pop,
                    src_transform=pop_transform,
                    src_crs="EPSG:4326",
                    dst_transform=transform,
                    dst_crs="EPSG:4326",
                    resampling=Resampling.nearest,
                )
                pop *= (abs(transform.a) / GHS_STEP) ** 2
                observed = np.isfinite(flooded) & (views > 0) & (perm != 1) & (ids > 0)
                hit = observed & (flooded > 0)
                k = len(g) + 1
                obs_area = np.bincount(ids[observed], weights=area[observed], minlength=k)
                fl_area = np.bincount(ids[hit], weights=area[hit], minlength=k)
                fl_pop = np.bincount(ids[hit], weights=pop[hit].astype("float64"), minlength=k)
                for i in np.flatnonzero(obs_area[1:] > 0):
                    rows.append(
                        dict(
                            dfo=int(number),
                            start=start,
                            end=end,
                            iso=iso,
                            gid=g["gid"].iloc[i],
                            region_area_km2=float(g["area_km2"].iloc[i]),
                            region_pop=float(region_pop[(iso, epoch)][i]),
                            observed_km2=float(obs_area[i + 1]),
                            flooded_km2=float(fl_area[i + 1]),
                            flooded_pop=float(fl_pop[i + 1]),
                            epoch=epoch,
                        )
                    )
        if n % 10 == 0:
            print(n, len(files), len(rows), flush=True)
    table = pl.DataFrame(rows)
    table.write_parquet(OUT / ("link_region_events.parquet" if LEVEL == 1 else "link_atom_events.parquet"))
    print(
        table.shape,
        table.group_by("iso").agg(pl.col("dfo").n_unique().alias("events"), pl.len().alias("rows")).sort("iso").rows(),
        flush=True,
    )


if __name__ == "__main__":
    main()
