"""
Rain along each storm's track from ERA5 daily total precipitation (task 2026-11-28c, part 2).

The raw daily files of the global covariate build were deleted after reduction, so each year is downloaded again,
reduced at once and deleted. For every case with days in the year, the precipitation of those UTC days is summed at the
case's cells; ``measures.py`` adds the years of a storm that crosses New Year and takes the largest cell.

Needs: cases.py. Usage: ``pixi run python experiments/storm_intensity_v2/storm_rain.py [first_year last_year]``
Output: data/processed/covariates/storm_v2/rain/<year>.parquet (case, row, column, rain_mm, days)
"""

import logging
import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data import copernicus as cop
from climate_risk.data import global_stats as gs

RAW = Path("data/raw/covariates/storm_rain")
OUT = Path("data/processed/covariates/storm_v2")
_log = logging.getLogger("storm_rain")


def reduce_year(path: Path, year: int, days: pl.DataFrame, cells: pl.DataFrame, lattice: dict) -> pl.DataFrame:
    """Sum one year's daily rain over each case's days at each of its cells."""
    parts = []
    with xr.open_dataset(path) as raw:
        data = gs.wrap_longitude(raw)
        time = next(name for name in ("valid_time", "time") if name in data.dims)
        rain = data["tp"].transpose(time, "latitude", "longitude")
        # Positions of the project's lattice rows and columns inside this file.
        row_at = rain.indexes["latitude"].get_indexer(lattice["latitude"], method="nearest", tolerance=0.01)
        column_at = rain.indexes["longitude"].get_indexer(lattice["longitude"], method="nearest", tolerance=0.01)
        if (row_at < 0).any() or (column_at < 0).any():
            raise ValueError(f"{path.name} does not cover the project's grid.")
        dates = rain[time].to_numpy().astype("datetime64[D]")
        wanted = days.filter(pl.col("date").dt.year() == year)
        for index, date in enumerate(dates):
            active = wanted.filter(pl.col("date") == date.item())
            if active.is_empty():
                continue
            field = rain.isel({time: index}).to_numpy()
            mine = cells.join(active, on="case", how="inner")
            values = field[row_at[mine["row"].to_numpy()], column_at[mine["column"].to_numpy()]]
            parts.append(
                mine.select("case", "row", "column").with_columns(
                    pl.Series("rain_mm", np.maximum(values.astype(np.float64), 0.0) * 1000.0)
                )
            )
    return pl.concat(parts).group_by("case", "row", "column").agg(pl.col("rain_mm").sum(), pl.len().alias("days"))


def main(first: int, last: int) -> None:
    days = pl.read_parquet(OUT / "case_days.parquet")
    cells = pl.read_parquet(OUT / "case_cells.parquet")
    grid = np.load("data/processed/covariates/tc_cells.npz")
    lattice = {"latitude": grid["latitude"], "longitude": grid["longitude"]}
    (OUT / "rain").mkdir(parents=True, exist_ok=True)
    client = cop.make_client(cop.CDS_URL)
    for year in range(first, last + 1):
        target = OUT / "rain" / f"{year}.parquet"
        if target.exists() or days.filter(pl.col("date").dt.year() == year).is_empty():
            continue
        raw = RAW / f"era5_daily_{year}.nc"
        cop.retrieve(client, cop.ERA5_DAILY, cop.era5_daily_request(year), raw)
        reduced = reduce_year(raw, year, days, cells, lattice)
        partial = target.with_suffix(".part")
        reduced.write_parquet(partial)
        partial.replace(target)
        raw.unlink()
        _log.info("rain %d done, %d case-cells", year, reduced.height)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("cdsapi").setLevel(logging.WARNING)
    arguments = [int(value) for value in sys.argv[1:3]]
    main(*(arguments or [1981, 2025]))
