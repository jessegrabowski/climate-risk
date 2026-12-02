from pathlib import Path

import numpy as np
import xarray as xr

from climate_risk.data.fetch import fetch
from climate_risk.data.source import DataSource

CHIRPS_ROOT = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0"
FIRST_YEAR = 1981
LAST_YEAR = 2025

# One global file per year, so the years get a directory of their own.
FOLDER = "chirps"


def pentad_source(year: int) -> DataSource:
    """
    Declare the global file of one year's pentad totals.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.

    Returns
    -------
    source : DataSource
        The year's NetCDF, about 0.9 GB.
    """
    filename = f"chirps-v3.0.{year}.pentads.nc"
    return DataSource(
        url=f"{CHIRPS_ROOT}/pentads/global/netcdf/{filename}",
        filename=filename,
        license="Public domain, with citation requested",
        citation=(
            "Climate Hazards Center (2025). CHIRPS: Rainfall Estimates from Rain Gauge and Satellite Observations "
            "(Version 3.0). UCSB. https://doi.org/10.15780/G2JQ0P"
        ),
        retrieved="2026-12-01",
    )


def transform_chirps_pentads(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the pentad totals from one year's file, without reading them.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``precip`` along ``time``, ``latitude`` and ``longitude``.

    Returns
    -------
    precip : DataArray
        Precipitation in mm per pentad along ``time``, ``latitude`` (ascending) and ``longitude``. ``time`` is the
        first day of each pentad. A cell CHIRPS does not estimate, such as one over the ocean, is NaN.
    """
    # The file stores cell centers as float32, so -59.975 reads back as -59.974998 and would miss a selection.
    return raw["precip"].assign_coords(
        latitude=np.round(raw["latitude"].to_numpy().astype("float64"), 3),
        longitude=np.round(raw["longitude"].to_numpy().astype("float64"), 3),
    )


def load_chirps_pentads(year: int, cache_dir: Path, *, force_reload: bool = False) -> xr.DataArray:
    """
    Load one year of CHIRPS v3 pentad precipitation over land from 60S to 60N, at 0.05 degrees.

    CHIRPS divides each month into six pentads: days 1-5, 6-10, 11-15, 16-20, 21-25 and 26 to the month's end. The
    year's file downloads into ``chirps/`` under ``cache_dir`` and is read where it lies. The returned array is
    backed by the open file, so select a region or period before computing on it. A whole year is about 5 GB in
    memory.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Download the year again. Default False.

    Returns
    -------
    precip : DataArray
        See :func:`transform_chirps_pentads`.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.chirps import load_chirps_pentads

        precip = load_chirps_pentads(2005, Path("data"))
        louisiana = precip.sel(latitude=slice(28, 32), longitude=slice(-92, -87)).load()
    """
    if not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f"CHIRPS v3's final record covers {FIRST_YEAR} to {LAST_YEAR}, not {year}")

    path = fetch(pentad_source(year), cache_dir / FOLDER, force=force_reload)

    return transform_chirps_pentads(xr.open_dataset(path, engine="h5netcdf"))
