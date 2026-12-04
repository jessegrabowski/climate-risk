from pathlib import Path

import xarray as xr

from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

ERA5_DATASET = "derived-era5-single-levels-daily-statistics"
FIRST_YEAR = 1940

# One file per year, so the years get a directory of their own.
FOLDER = "era5"

ERA5_PRECIPITATION = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{ERA5_DATASET}",
    license="CC-BY 4.0",
    citation=(
        "Copernicus Climate Change Service (2024). ERA5 post-processed daily statistics on single levels from 1940 to "
        "present. Copernicus Climate Change Service Climate Data Store, https://doi.org/10.24381/cds.4991cf48"
    ),
    retrieved="2026-12-02",
)


def era5_precipitation_request(year: int) -> dict[str, object]:
    """
    Build the request for one year of daily precipitation totals over the UTC day, for the whole globe.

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
        "product_type": "reanalysis",
        "variable": ["total_precipitation"],
        "year": str(year),
        "month": [f"{month:02d}" for month in range(1, 13)],
        "day": [f"{day:02d}" for day in range(1, 32)],
        "daily_statistic": "daily_sum",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "data_format": "netcdf",
    }


def transform_era5_precipitation(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the daily precipitation from one year's file.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``tp`` in meters of water along ``valid_time``, ``latitude`` and ``longitude``.

    Returns
    -------
    precip : DataArray
        ``tp`` as published, in meters of water per day along ``valid_time``, ``latitude`` and ``longitude``, with
        longitude from -180 to 180 so that a region that crosses the prime meridian is one slice. The day is the UTC
        day.
    """
    precip = raw["tp"]
    longitude = precip["longitude"].to_numpy()

    return precip.assign_coords(longitude=((longitude + 180) % 360) - 180).sortby("longitude")


def load_era5_precipitation(year: int, cache_dir: Path, *, force_reload: bool = False) -> xr.DataArray:
    """
    Load one year of ERA5 daily precipitation for the whole globe on a 0.25 degree grid.

    The year is requested from the Copernicus Climate Data Store into ``era5/`` under ``cache_dir``, which needs a key
    in ``~/.cdsapirc`` and the dataset's license accepted on its page. A year is a download of about 630 MB and 1.5 GB
    in memory. The values are read from the file as they are used, so select a region before loading.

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
    precip : DataArray
        See :func:`transform_era5_precipitation`.

    Examples
    --------
    Load a year and cut out the Gulf coast. Latitude runs from north to south:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.era5 import load_era5_precipitation

        precip = load_era5_precipitation(2005, Path("data"))
        gulf = precip.sel(latitude=slice(36, 25), longitude=slice(-96, -80)).load()
    """
    if year < FIRST_YEAR:
        raise ValueError(f"ERA5's daily statistics start in {FIRST_YEAR}, so there is no {year}")

    path = retrieve(
        ERA5_DATASET,
        era5_precipitation_request(year),
        cache_dir / FOLDER / f"daily_precipitation_{year}.nc",
        force=force_reload,
    )

    return transform_era5_precipitation(xr.open_dataset(path, engine="h5netcdf"))
