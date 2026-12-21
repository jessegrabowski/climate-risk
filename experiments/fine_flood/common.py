"""
Shared helpers for the fine-flood test (task 8 Dec b): Laos geometry, Global Flood Database footprints, EM-DAT floods.

Global Flood Database v3 GeoTIFF bands (per event, MODIS 250 m, EPSG:4326): flooded, duration, clear_views, clear_perc,
jrc_perm_water. An event file only spans the event's own bounding box, so every read is a window onto Laos.
"""

import re

from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import rasterio

from rasterio.features import rasterize
from rasterio.windows import Window

from climate_risk.data.gadm import load_units_in_country
from climate_risk.data_functions.emdat_processing import event_units, load_emdat_events

CACHE = Path("data")
GFD = CACHE / "raw/fine_flood/gfd_v3"
RESULTS = Path("results/2026-12-08-fine-flood")
LAOS_BOX = (100.0, 13.9, 107.7, 22.5)  # lon_min, lat_min, lon_max, lat_max
YEARS = (2000, 2018)  # the Global Flood Database's own span
NAME = re.compile(
    r"DFO_(\d+)_From_(\d{8})_to_(\d{8})(?:\d{10}-\d{10})?\.tif"
)  # large footprints come as several tiles with a longer suffix


def laos_units(level: int) -> gpd.GeoDataFrame:
    return load_units_in_country("LAO", level, CACHE)


def gfd_events() -> list[dict]:
    """Every downloaded footprint with its DFO id and start and end date; ``paths`` lists the tiles of a footprint exported in pieces (``path`` is the first)."""
    out: dict[int, dict] = {}
    for path in sorted(
        [
            *GFD.glob("DFO_*.tif"),
            *(GFD.parent / "gfd_v3_stage3").glob("DFO_*.tif"),
            *(GFD.parent / "gfd_v3_nafr").glob("DFO_*.tif"),
            *(GFD.parent / "gfd_v3_outlook").glob("DFO_*.tif"),
        ]
    ):
        number, start, end = NAME.fullmatch(path.name).groups()
        if int(number) in out:
            out[int(number)]["paths"].append(path)
            continue
        out[int(number)] = dict(
            dfo=int(number),
            path=path,
            paths=[path],
            start=date(int(start[:4]), int(start[4:6]), int(start[6:])),
            end=date(int(end[:4]), int(end[4:6]), int(end[6:])),
        )
    return list(out.values())


def district_level(iso: str) -> int:
    """GADM level used as 'district': 2 everywhere except Libya, which GADM only has down to level 1 (22 districts)."""
    return 1 if iso == "LBY" else 2


STEP = 0.002245788  # the footprint grid's pixel size in degrees
ORIGIN = (
    100.0 - 0.204 * STEP,
    22.5 + 0.754 * STEP,
)  # upper-left corner of the Laos grid (on the footprints' own lattice)
NY, NX = int(round((22.5 - 13.9) / STEP)) + 2, int(round((107.7 - 100.0) / STEP)) + 2
TRANSFORM = rasterio.Affine(STEP, 0, ORIGIN[0], 0, -STEP, ORIGIN[1])


def read_laos(path: Path) -> dict | None:
    """
    The five bands of one footprint on the fixed Laos grid (NY, NX), NaN where the footprint has no pixel; None if the
    footprint's extent does not reach the Laos box.
    """
    with rasterio.open(path) as src:
        b = src.bounds
        if b.right <= LAOS_BOX[0] or b.left >= LAOS_BOX[2] or b.top <= LAOS_BOX[1] or b.bottom >= LAOS_BOX[3]:
            return None
        col = int(round((ORIGIN[0] - b.left) / STEP))
        row = int(round((b.top - ORIGIN[1]) / STEP))
        window = Window(col, row, NX, NY)
        data = src.read(window=window, boundless=True, fill_value=np.nan).astype("float32")
        return dict(
            bands={name: data[i] for i, name in enumerate(src.descriptions)}, transform=TRANSFORM, shape=(NY, NX)
        )


def mask_of(geometries, transform, shape) -> np.ndarray:
    """True where a pixel centre lies inside the geometries."""
    return rasterize(
        [(g, 1) for g in geometries], out_shape=shape, transform=transform, fill=0, dtype="uint8", all_touched=False
    ).astype(bool)


def emdat_laos_floods() -> pl.DataFrame:
    """Laos flood events with start and end dates and their GADM unit ids, 2000-2018."""
    events = load_emdat_events(CACHE)
    floods = events.filter((pl.col("ISO") == "LAO") & (pl.col("Disaster Type") == "Flood"))
    units = event_units(floods).group_by("DisNo.").agg(pl.col("gid"), pl.col("admin_level"))
    rows = []
    for r in floods.iter_rows(named=True):
        start = r["date"]
        end_year = r["End Year"] or start.year
        end_month = r["End Month"] or start.month
        end_day = r["End Day"]
        if end_day is None:
            nxt = date(end_year + (end_month == 12), end_month % 12 + 1, 1)
            end = nxt - timedelta(days=1)
        else:
            end = date(end_year, end_month, end_day)
        rows.append(dict(disno=r["DisNo."], start=start, end=end, location=r["Location"]))
    out = pl.DataFrame(rows).join(units.rename({"DisNo.": "disno"}), on="disno", how="left")
    return out.filter(pl.col("start").dt.year().is_between(*YEARS))
