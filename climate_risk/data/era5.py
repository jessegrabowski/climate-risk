from pathlib import Path

import numpy as np
import xarray as xr

from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

ERA5_DATASET = "derived-era5-single-levels-daily-statistics"
FIRST_YEAR = 1940
LAST_YEAR = 2025
WINDOW_DAYS = 5

# One file per year, and per region when a region is asked for, so the years get a directory of their own.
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


def era5_precipitation_request(year: int, area: tuple[float, float, float, float] | None = None) -> dict[str, object]:
    """
    Build the request for one year of daily precipitation totals over the UTC day.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.
    area : tuple of float, optional
        Region as (west, south, east, north) in degrees. Default None, the whole globe.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys. The dataset takes a region as north, west, south, east, so the
        order changes here.
    """
    request: dict[str, object] = {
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
    if area is not None:
        west, south, east, north = area
        request["area"] = [north, west, south, east]

    return request


def transform_era5_precipitation(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the daily precipitation from one year's file, in millimeters.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``tp`` in meters of water along ``valid_time`` (or ``time``), ``latitude`` and
        ``longitude``.

    Returns
    -------
    precip : DataArray
        Precipitation in mm per day along ``time``, ``latitude`` and ``longitude``. Longitude runs from -180 to 180,
        so a region that crosses the prime meridian is one slice. The day is the UTC day.
    """
    precip = raw["tp"].rename({"valid_time": "time"}) if "valid_time" in raw["tp"].dims else raw["tp"]
    longitude = precip["longitude"].to_numpy()
    if longitude.max() > 180:
        precip = precip.assign_coords(longitude=((longitude + 180) % 360) - 180)

    millimeters = (precip.sortby("longitude") * 1000.0).astype("float32").rename("precip")
    # The file's attributes describe meters, and the values are no longer.
    millimeters.attrs = {"long_name": "Daily total precipitation", "units": "mm"}

    return millimeters


def wettest_five_days(precip: xr.DataArray, window: int = WINDOW_DAYS) -> xr.DataArray:
    """
    Find the largest total over any run of consecutive days in the year, the ETCCDI index Rx5day.

    Parameters
    ----------
    precip : DataArray
        Daily precipitation in mm along ``time``, one calendar year.
    window : int, optional
        Number of consecutive days. Default 5.

    Returns
    -------
    rx5day : DataArray
        The largest ``window``-day total in mm for each cell. A window never crosses the end of the year, and a cell
        with a missing day is NaN.
    """
    if precip.sizes["time"] < window:
        raise ValueError(f"{precip.sizes['time']} days is shorter than a window of {window}")

    values = precip.transpose("time", ...).to_numpy().astype("float64")
    running = np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)], axis=0)
    largest = (running[window:] - running[:-window]).max(axis=0)

    return xr.DataArray(
        largest.astype("float32"),
        dims=[dim for dim in precip.dims if dim != "time"],
        coords={dim: precip[dim] for dim in precip.dims if dim != "time"},
        name="rx5day",
    )


def load_era5_precipitation(
    year: int,
    cache_dir: Path,
    *,
    area: tuple[float, float, float, float] | None = None,
    force_reload: bool = False,
) -> xr.DataArray:
    """
    Load one year of ERA5 daily precipitation on a 0.25 degree grid, for the globe or one region.

    The year is requested from the Copernicus Climate Data Store into ``era5/`` under ``cache_dir``, which needs a key
    in ``~/.cdsapirc`` and the dataset's license accepted on its page. A whole year of the globe is 1.5 GB in memory,
    so pass ``area`` for a region.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.
    cache_dir : Path
        Directory the source caches live under.
    area : tuple of float, optional
        Region as (west, south, east, north) in degrees. Default None, the whole globe.
    force_reload : bool, optional
        Request the year again. Default False.

    Returns
    -------
    precip : DataArray
        See :func:`transform_era5_precipitation`.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.era5 import load_era5_precipitation, wettest_five_days

        precip = load_era5_precipitation(2005, Path("data"), area=(-92, 28, -87, 32))
        rx5day = wettest_five_days(precip)
    """
    if not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f"ERA5's daily statistics are loaded for {FIRST_YEAR} to {LAST_YEAR}, not {year}")

    name = f"daily_precipitation_{year}"
    if area is not None:
        name += "_" + "_".join(f"{edge:g}" for edge in area)

    path = retrieve(
        ERA5_DATASET, era5_precipitation_request(year, area), cache_dir / FOLDER / f"{name}.nc", force=force_reload
    )
    with xr.open_dataset(path, engine="h5netcdf") as raw:
        return transform_era5_precipitation(raw).load()
