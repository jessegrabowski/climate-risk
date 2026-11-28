"""
Daily maximum storm surge at coastal stations from the GTSM reanalysis (Copernicus Climate Data Store).

The Global Tide and Surge Model, version 3.0, forced with ERA5 wind and pressure, 1950 to 2024. The "surge residual" is
the water level with the tide removed. Its authors note that ERA5 underestimates the surge of tropical cyclones, so it
is read here for change over time and not for levels.
"""

import tempfile
import zipfile

from pathlib import Path

import numpy as np
import xarray as xr

from climate_risk.data.source import ApiSource

GTSM_DATASET = "sis-water-level-change-timeseries-cmip6"
LAST_YEAR = 2024

GTSM_SURGE = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{GTSM_DATASET}",
    license="CC-BY 4.0",
    citation=(
        "Yan, K., S. Muis, M. Irazoqui and M. Verlaan (2020). Water level change time series for the globe from 1950 "
        "to 2050 derived from reanalysis and high resolution CMIP6 climate projections. Copernicus Climate Change "
        "Service Climate Data Store, https://doi.org/10.24381/cds.a6d42d60"
    ),
    retrieved="2026-11-28",
)


def gtsm_surge_request(year: int) -> dict:
    """Daily maximum surge residual of the ERA5-forced reanalysis for one year."""
    return {
        "variable": ["storm_surge_residual"],
        "experiment": "reanalysis",
        "temporal_aggregation": "daily_maximum",
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "version": ["v3"],
    }


def read_surge_archive(path: Path) -> xr.DataArray:
    """
    Read one downloaded archive of monthly files.

    Parameters
    ----------
    path : Path
        Zip archive holding one NetCDF file per month.

    Returns
    -------
    surge : DataArray
        Metres, dimensions ``time`` (days) and ``stations``, with ``station_x_coordinate`` (longitude) and
        ``station_y_coordinate`` (latitude) along ``stations``, as float32.
    """
    months = []
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            target = archive.extract(name, folder)
            with xr.open_dataset(target) as data:
                months.append(data["surge"].load().astype(np.float32))

    return xr.concat(months, dim="time", coords="different", compat="equals", join="exact").sortby("time")
