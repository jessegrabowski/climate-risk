"""
Drought hazards per country and year (task 2026-11-28d, part 3).

    spi3_min     lowest 3-month standardized precipitation index of any month of the year (ERA5, 0.25 degrees)
    spi12_min    the same with 12-month totals; spi12_min_lag is last year's value
    soil_min     lowest monthly soil-moisture anomaly of the year (ERA5-Land layer 1, 0.1 degrees)

Indices are computed pixel by pixel against all years used (precipitation 1980-2023, soil 1981-2023), then averaged
over each country by area (``_mean``) and by area times population of the nearest GHS-POP epoch (``_popmean``).

Needs: drought/download.py (both). Usage: ``pixi run python experiments/drought/hazards.py``
Output: data/processed/covariates/drought/drought_country_year.parquet
"""

import logging

from collections.abc import Callable
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data import drought_stats as ds
from climate_risk.data import global_stats as gs
from climate_risk.data.covariate_table import PolygonReducer
from climate_risk.data.global_population import nearest_epoch

RAW = Path("data/raw/covariates/drought")
GLOBAL = Path("data/processed/covariates/global")
OUT = Path("data/processed/covariates/drought")
LAST = 2023
_log = logging.getLogger("drought_hazards")


def open_months(kind: str, variable: str, first: int) -> list[xr.DataArray]:
    """
    The blocks of one variable in time order, each a lazy (time, latitude, longitude) array.

    The blocks are not concatenated: that would read everything, and global soil moisture is larger than memory.
    Together they are checked to be every month from ``first`` to the last year.
    """
    parts = []
    for path in sorted(RAW.glob(f"{kind}_*.nc")):
        data = xr.open_dataset(path, chunks=None)
        time = "valid_time" if "valid_time" in data.dims else "time"
        parts.append(data[variable].rename({time: "time"}).reset_coords(drop=True).transpose("time", ...))
    months = np.concatenate([part["time"].to_numpy() for part in parts]).astype("datetime64[M]")
    expected = np.arange(np.datetime64(f"{first}-01"), np.datetime64(f"{LAST + 1}-01"))
    if not np.array_equal(months, expected):
        raise ValueError(f"{kind}: expected every month from {first} to {LAST}, found {len(months)} months.")
    return parts


def by_strip(kind: str, variable: str, first: int, reduce: Callable, rows: int) -> dict[str, np.ndarray]:
    """Apply ``reduce`` (months x strip -> {name: years x strip}) to one latitude strip at a time."""
    out: dict[str, np.ndarray] = {}
    parts = open_months(kind, variable, first)
    latitude = parts[0]["latitude"].to_numpy()
    # Longitudes in -180..180, ascending, as in the project's other grids.
    wrapped = gs.wrap_longitude(parts[0].isel(time=0, latitude=0, drop=True).to_dataset(name=variable))
    longitude = wrapped["longitude"].to_numpy()
    stored = parts[0]["longitude"].to_numpy()
    order = np.argsort(((stored + 180) % 360) - 180, kind="stable")
    assert np.allclose(((stored[order] + 180) % 360) - 180, longitude), "longitude order differs"
    for part in parts[1:]:
        assert np.array_equal(part["latitude"], latitude) and np.array_equal(part["longitude"], stored)
    shape = (sum(part.sizes["time"] for part in parts), len(latitude), len(longitude))
    for start in range(0, shape[1], rows):
        pieces = [part.isel(latitude=slice(start, start + rows)).to_numpy()[:, :, order] for part in parts]
        strip = np.concatenate(pieces)
        del pieces
        for name, values in reduce(strip).items():
            if name not in out:
                out[name] = np.full((values.shape[0], shape[1], shape[2]), np.nan, dtype=np.float32)
            out[name][:, start : start + rows] = values
        _log.info("%s rows %d of %d", kind, min(start + rows, shape[1]), shape[1])
    out["latitude"], out["longitude"] = latitude, longitude
    return out


def precipitation(strip: np.ndarray) -> dict[str, np.ndarray]:
    # ERA5 monthly means of total precipitation are metres per day; the index only needs totals up to a constant
    # per calendar month, so the month lengths (leap Februaries apart) are applied for the totals to be sums.
    days = np.tile([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], strip.shape[0] // 12)
    millimetres = np.maximum(strip, 0.0) * days[:, None, None] * 1000.0
    return {f"spi{window}_min": ds.yearly_minimum(ds.spi(millimetres, window)) for window in (3, 12)}


def soil(strip: np.ndarray) -> dict[str, np.ndarray]:
    return {"soil_min": ds.yearly_minimum(ds.monthly_anomaly(strip))}


def to_countries(fields: dict[str, np.ndarray], years: range, population_stem: str) -> pl.DataFrame:
    """Area and population-weighted country means of each yearly field."""
    countries = gpd.read_file(GLOBAL / "boundaries_country.gpkg").reset_index(drop=True)
    lat, lon = fields["latitude"], fields["longitude"]
    reducer = PolygonReducer(countries.geometry, lon, lat)
    names = [name for name in fields if name not in ("latitude", "longitude")]
    frames = []
    for i, year in enumerate(years):
        people = np.load(GLOBAL / f"population_{population_stem}_{nearest_epoch(year)}.npy")
        assert people.shape == (len(lat), len(lon)), "the population grid does not match the field"
        columns: dict[str, object] = {"ISO": countries["GID_0"].to_numpy(), "year": np.full(len(countries), year)}
        for name in names:
            columns[f"{name}_mean"] = reducer.mean(fields[name][i])
            columns[f"{name}_popmean"] = reducer.weighted_mean(fields[name][i], people)
        frames.append(pl.DataFrame(columns, nan_to_null=True))
    return pl.concat(frames)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rain = by_strip("precip", "tp", 1979, precipitation, 60)
    # The population grids were made on the lattice of the project's ERA5 files; check it is the same one.
    with xr.open_dataset(GLOBAL / "era5_daily_2000.nc") as reference:
        assert np.allclose(reference["latitude"], rain["latitude"]), "latitudes differ from the project grid"
        assert np.allclose(reference["longitude"], rain["longitude"]), "longitudes differ from the project grid"
    # The first year (1979) has no complete 12-month window before December and is dropped.
    rain = {name: values[1:] if values.ndim == 3 else values for name, values in rain.items()}
    table = to_countries(rain, range(1980, LAST + 1), "era5_daily")
    del rain
    moisture = by_strip("soil", "swvl1", 1981, soil, 90)
    with xr.open_dataset(GLOBAL / "era5land_2000.nc") as reference:
        assert np.allclose(reference["latitude"], moisture["latitude"]), "latitudes differ from the project grid"
        assert np.allclose(reference["longitude"], moisture["longitude"]), "longitudes differ from the project grid"
    table = table.join(to_countries(moisture, range(1981, LAST + 1), "era5land"), on=["ISO", "year"], how="left")
    lag = table.select(
        "ISO",
        (pl.col("year") + 1).alias("year"),
        pl.col("spi12_min_mean").alias("spi12_min_lag_mean"),
        pl.col("spi12_min_popmean").alias("spi12_min_lag_popmean"),
    )
    table = table.join(lag, on=["ISO", "year"], how="left").filter(pl.col("year") >= 1981).sort("ISO", "year")
    table.write_parquet(OUT / "drought_country_year.parquet")
    _log.info("%d country-years written", table.height)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
