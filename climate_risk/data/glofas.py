from pathlib import Path

import numpy as np
import xarray as xr

from climate_risk.data.copernicus import FLOOD_DATA_STORE, retrieve
from climate_risk.data.source import ApiSource

GLOFAS_DATASET = "cems-glofas-historical"
FIRST_YEAR = 1979
LAST_YEAR = 2025

# One file per year, and per region when a region is asked for, so the years get a directory of their own.
FOLDER = "glofas"

GLOFAS = ApiSource(
    url=f"{FLOOD_DATA_STORE}/datasets/{GLOFAS_DATASET}",
    license="CEMS-FLOODS datasets licence",
    citation=(
        "Copernicus Emergency Management Service. River discharge and related historical data from the Global Flood "
        "Awareness System, version 5.0. Copernicus Climate Change Service (C3S) Climate Data Store (CDS), "
        "https://doi.org/10.24381/cds.a4fdd6b9"
    ),
    retrieved="2026-12-02",
)


def glofas_request(year: int, area: tuple[float, float, float, float] | None = None) -> dict[str, object]:
    """
    Build the request for one year of daily river discharge.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.
    area : tuple of float, optional
        Region as (west, south, east, north) in degrees. Default None, the whole globe.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys, for the consolidated product of version 5.0, the only version the
        loader reads. The dataset takes a region as north, west, south, east, so the order changes here.
    """
    request: dict[str, object] = {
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
    if area is not None:
        west, south, east, north = area
        request["area"] = [north, west, south, east]

    return request


def transform_glofas_discharge(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the daily discharge from one year's file.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``avg_dis`` (or ``dis24``) along ``valid_time``, ``latitude`` and ``longitude``.
        ``valid_time`` is the end of the 24 hours a value averages, so a year's file runs from 2 January to 1 January
        of the next.

    Returns
    -------
    discharge : DataArray
        The mean discharge of each day in m3 per second along ``time``, ``latitude`` and ``longitude``, with ``time``
        the day averaged and longitude from -180 to 180. The sea is NaN.
    """
    name = next((name for name in ("avg_dis", "dis24") if name in raw.data_vars), None)
    if name is None:
        raise ValueError(f"The file holds {list(raw.data_vars)}, not a discharge")

    discharge = raw[name].rename({"valid_time": "time"})
    discharge = discharge.assign_coords(time=discharge["time"] - np.timedelta64(1, "D"))
    longitude = discharge["longitude"].to_numpy()
    if longitude.max() > 180:
        discharge = discharge.assign_coords(longitude=((longitude + 180) % 360) - 180)
    discharge = discharge.drop_vars([coord for coord in discharge.coords if coord not in discharge.dims])

    result = discharge.sortby("longitude").astype("float32").rename("discharge")
    result.attrs = {"long_name": "Mean river discharge of the day", "units": "m3 s-1"}

    return result


def annual_peak(discharge: xr.DataArray) -> xr.DataArray:
    """
    Find the largest daily discharge of the year in each cell.

    Parameters
    ----------
    discharge : DataArray
        Daily discharge along ``time``, from one year's file.

    Returns
    -------
    peak : DataArray
        The largest day's discharge in m3 per second for each cell. A cell with no value on any day is NaN.
    """
    peak = discharge.max("time", skipna=True).rename("peak")
    peak.attrs = {"long_name": "Largest daily discharge of the year", "units": "m3 s-1"}

    return peak


def load_glofas_discharge(
    year: int,
    cache_dir: Path,
    *,
    area: tuple[float, float, float, float] | None = None,
    force_reload: bool = False,
) -> xr.DataArray:
    """
    Load one year of GloFAS daily river discharge on a 0.05 degree grid, for the globe or one region.

    The year is requested from the Copernicus flood data store into ``glofas/`` under ``cache_dir``, which needs a key
    in ``~/.cdsapirc`` and the dataset's license accepted on its page. The key is the same as for the Climate Data
    Store, and the license is accepted separately. A year of the globe is large, so pass ``area`` for a region.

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
    discharge : DataArray
        See :func:`transform_glofas_discharge`.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.glofas import annual_peak, load_glofas_discharge

        discharge = load_glofas_discharge(2005, Path("data"), area=(-96, 25, -80, 36))
        peak = annual_peak(discharge)
    """
    if not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f"GloFAS's historical discharge is loaded for {FIRST_YEAR} to {LAST_YEAR}, not {year}")

    name = f"river_discharge_{year}"
    if area is not None:
        name += "_" + "_".join(f"{edge:g}" for edge in area)

    path = retrieve(
        GLOFAS_DATASET,
        glofas_request(year, area),
        cache_dir / FOLDER / f"{name}.nc",
        force=force_reload,
        data_store=FLOOD_DATA_STORE,
    )
    with xr.open_dataset(path, engine="h5netcdf") as raw:
        return transform_glofas_discharge(raw).load()
