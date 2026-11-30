"""
CMIP6 monthly rain -> country drought indices (queue Q6).

Per model: SPI-3 and SPI-12 on the model's own grid, with the gamma distribution fitted to that model's historical
years (1994-2014) and applied to its future years; the lowest value of each year; interpolated to the ERA5 lattice and
averaged over each country by population (GHS-POP 2020), as the observed index is. Saved: the mean over 1995-2014 and
over 2041-2060 and 2081-2100.

Usage: ``pixi run python experiments/scenarios/pr_spi.py`` (after ``download_pr.py``)
"""

import logging
import sys

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data import cmip6_pr
from climate_risk.data import drought_stats as ds
from climate_risk.data.covariate_table import PolygonReducer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cmip6"))

from country_deltas import to_lattice

CACHE = Path("data")
GLOBAL = CACHE / "processed" / "covariates" / "global"
OUT = CACHE / "processed" / "scenarios"
WINDOWS = {"historical": {"1995-2014": (1995, 2014)}}
FUTURE = {"2041-2060": (2041, 2060), "2081-2100": (2081, 2100)}
_log = logging.getLogger("pr_spi")


def block(field: xr.DataArray, first: int, last: int) -> np.ndarray:
    """The months of ``first - 1`` to ``last`` as an array; every one of them must be there."""
    part = field.sel(time=slice((first - 1) * 12, last * 12 + 11))
    expected = np.arange((first - 1) * 12, last * 12 + 12)
    if not np.array_equal(part["time"].to_numpy(), expected):
        raise ValueError(f"months of {first - 1}-{last} are incomplete")
    return np.asarray(part.to_numpy(), dtype=np.float64)


def yearly(monthly: np.ndarray, reference: np.ndarray, window: int) -> np.ndarray:
    """Yearly minima of the index, without the leading year that only completes the first sums."""
    return ds.yearly_minimum(ds.spi(monthly, window, reference=reference))[1:]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    boundaries = gpd.read_file(GLOBAL / "boundaries_country.gpkg").reset_index(drop=True)
    with xr.open_dataset(GLOBAL / "era5_daily_2020.nc") as template:
        lon, lat = template["longitude"].to_numpy(), template["latitude"].to_numpy()
    reducer = PolygonReducer(boundaries.geometry, lon, lat)
    people = np.load(GLOBAL / "population_era5_daily_2020.npy")
    directory = cmip6_pr.raw_directory(CACHE)
    rows = []
    for history in sorted(directory.glob("*_historical.zip")):
        model = history.stem.removesuffix("_historical")
        base = cmip6_pr.read_monthly(history)
        reference = block(base, 1995, 2014)
        for archive in sorted(directory.glob(f"{model}_*.zip")):
            experiment = archive.stem.removeprefix(f"{model}_")
            if experiment != "historical" and not experiment.startswith("ssp"):
                continue  # a model whose name starts with another model's name
            field = base if experiment == "historical" else cmip6_pr.read_monthly(archive)
            if not np.array_equal(field["latitude"], base["latitude"]):
                raise ValueError(f"{archive.name}: another grid than the historical file")
            for window, (first, last) in (WINDOWS.get(experiment) or FUTURE).items():
                monthly = block(field, first, last)
                columns = {}
                for months in (3, 12):
                    values = xr.DataArray(
                        yearly(monthly, reference, months),
                        dims=("year", "latitude", "longitude"),
                        coords={
                            "year": np.arange(first, last + 1),
                            "latitude": field["latitude"],
                            "longitude": field["longitude"],
                        },
                    )
                    country = reducer.weighted_mean(to_lattice(values, lon, lat), people)
                    columns[f"spi{months}_min"] = np.nanmean(country, axis=0)
                rows.append(
                    pl.DataFrame({"ISO": boundaries["GID_0"].to_numpy(), **columns}, nan_to_null=True).with_columns(
                        model=pl.lit(model), scenario=pl.lit(experiment), window=pl.lit(window)
                    )
                )
            _log.info("%s %s", model, experiment)
    pl.concat(rows).write_parquet(OUT / "cmip6_spi.parquet")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
