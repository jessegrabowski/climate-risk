from pathlib import Path

import numpy as np
import xarray as xr

from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

ERA5_LAND_DATASET = "reanalysis-era5-land-monthly-means"
FIRST_YEAR = 1950

FOLDER = "era5_land"

ERA5_LAND = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{ERA5_LAND_DATASET}",
    license="CC-BY 4.0",
    citation=(
        "Muñoz Sabater, J. (2019). ERA5-Land monthly averaged data from 1950 to present. Copernicus Climate Change "
        "Service (C3S) Climate Data Store (CDS), https://doi.org/10.24381/cds.68d2bb30"
    ),
    retrieved="2026-12-02",
)

VARIABLES = ["volumetric_soil_water_layer_1", "2m_temperature", "total_precipitation", "potential_evaporation"]


def era5_land_request(year: int) -> dict[str, object]:
    """
    Build the request for one year of monthly means of the four variables, for the whole globe.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` on.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys.
    """
    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": list(VARIABLES),
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def transform_era5_land_months(raw: xr.Dataset) -> xr.Dataset:
    """
    Put one year's file on longitudes from -180 to 180, with cell centers on exact tenths of a degree.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``swvl1``, ``t2m``, ``tp`` and ``pev`` along ``valid_time``, ``latitude`` and
        ``longitude``.

    Returns
    -------
    months : Dataset
        The file's variables, names, units and signs as published: ``swvl1`` in m3 of water per m3 of soil in the top
        7 cm layer, ``t2m`` in kelvin at 2 m, and ``tp`` and ``pev`` in meters of water per day. ``pev`` counts water
        leaving the surface as negative. Each is a monthly mean along ``valid_time``, ``latitude`` and ``longitude``,
        and is NaN over the sea. Longitude runs from -180 to 180.
    """
    # The file's cell centers carry float noise, and so does the wrap, so a slice bound on a center would miss it.
    longitude = ((raw["longitude"].to_numpy() + 180) % 360) - 180

    return raw.assign_coords(
        latitude=np.round(raw["latitude"].to_numpy(), 3),
        longitude=np.round(longitude, 3),
    ).sortby("longitude")


def load_era5_land_monthly(year: int, cache_dir: Path, *, force_reload: bool = False) -> xr.Dataset:
    """
    Load one year of ERA5-Land monthly means for the whole globe on a 0.1 degree grid.

    The year is requested from the Copernicus Climate Data Store into ``era5_land/`` under ``cache_dir``, which needs
    a key in ``~/.cdsapirc`` and the dataset's license accepted on its page. A year is a download of about 210 MB and
    about 1.2 GB in memory as float32. The values are read from the file as they are used, so select a region before
    loading.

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
    months : Dataset
        See :func:`transform_era5_land_months`.

    Examples
    --------
    Load a year and cut out the Gulf coast's rain in meters per day. Latitude runs from north to south:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.era5_land import load_era5_land_monthly

        months = load_era5_land_monthly(2005, Path("data"))
        rain = months["tp"].sel(latitude=slice(36, 25), longitude=slice(-96, -80)).load()
    """
    if year < FIRST_YEAR:
        raise ValueError(f"ERA5-Land's monthly means run from {FIRST_YEAR} onward, so there is no {year}")

    path = retrieve(
        ERA5_LAND_DATASET, era5_land_request(year), cache_dir / FOLDER / f"monthly_means_{year}.nc", force=force_reload
    )

    return transform_era5_land_months(xr.open_dataset(path, engine="h5netcdf"))
