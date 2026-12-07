from pathlib import Path

import xarray as xr

from climate_risk.data.copernicus import FLOOD_DATA_STORE, retrieve
from climate_risk.data.source import ApiSource

GLOFAS_DATASET = "cems-glofas-historical"
FIRST_YEAR = 1979

# One file per year, so the years get a directory of their own.
FOLDER = "glofas"

GLOFAS = ApiSource(
    url=f"{FLOOD_DATA_STORE}/datasets/{GLOFAS_DATASET}",
    license="CEMS-FLOODS datasets licence",
    citation=(
        "Joint Research Centre, Copernicus Emergency Management Service (2019). River discharge and related historical "
        "data from the Global Flood Awareness System. Early Warning Data Store (EWDS). "
        "https://doi.org/10.24381/cds.a4fdd6b9"
    ),
    retrieved="2026-12-04",
)


def glofas_request(year: int) -> dict[str, object]:
    """
    Build the request for one year of daily river discharge, for the whole globe.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` on.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys, for the consolidated product of version 5.0, the only version the
        loader reads.
    """
    return {
        "system_version": ["version_5_0"],
        "hydrological_model": ["lisflood"],
        "product_type": ["consolidated"],
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "timespan": ["time_mean"],
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "day": [f"{day:02d}" for day in range(1, 32)],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def transform_glofas_discharge(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the daily discharge from one year's file.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``avg_dis`` along ``valid_time``, ``latitude`` and ``longitude``.

    Returns
    -------
    discharge : DataArray
        ``avg_dis`` as published, the mean discharge of a day in m3 per second along ``valid_time``, ``latitude`` and
        ``longitude``, with longitude from -180 to 180. The sea is NaN. ``valid_time`` marks the end of the 24 hours a
        value averages, so a year's file runs from 2 January to 1 January of the next.
    """
    return raw["avg_dis"]


def load_glofas_discharge(year: int, cache_dir: Path, *, force_reload: bool = False) -> xr.DataArray:
    """
    Load one year of GloFAS daily river discharge for the whole globe on a 0.05 degree grid.

    The year is requested from the Copernicus flood data store into ``glofas/`` under ``cache_dir``, which needs a key
    in ``~/.cdsapirc`` and the dataset's license accepted on its page. The key is the same as for the Climate Data
    Store, and the license is accepted separately. A year is a download of about 2.5 GB and 32 GB in memory. The values
    are read from the file as they are used, so select a region before loading. A year the store is still publishing is
    stored as it was answered, so request it again with ``force_reload=True`` once the year is complete.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` on.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Request the year again. Default False.

    Returns
    -------
    discharge : DataArray
        See :func:`transform_glofas_discharge`.

    Examples
    --------
    Load a year, cut out the Gulf coast and take each cell's largest day. Latitude runs from north to south:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.glofas import load_glofas_discharge

        discharge = load_glofas_discharge(2005, Path("data"))
        gulf = discharge.sel(latitude=slice(36, 25), longitude=slice(-96, -80)).load()
        peak = gulf.max("valid_time")
    """
    if year < FIRST_YEAR:
        raise ValueError(f"GloFAS's historical discharge starts in {FIRST_YEAR}, so there is no {year}")

    path = retrieve(
        GLOFAS_DATASET,
        glofas_request(year),
        cache_dir / FOLDER / f"river_discharge_{year}.nc",
        force=force_reload,
        data_store=FLOOD_DATA_STORE,
    )

    return transform_glofas_discharge(xr.open_dataset(path, engine="h5netcdf"))
