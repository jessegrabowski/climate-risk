import contextlib
import io
import zipfile

from collections.abc import Iterable
from pathlib import Path

import xarray as xr

from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

GTSM_DATASET = "sis-water-level-change-timeseries-cmip6"
FIRST_YEAR = 1950
LAST_YEAR = 2024

# One archive per year, so the years get a directory of their own.
FOLDER = "gtsm"

GTSM_SURGE = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{GTSM_DATASET}",
    license="CC-BY 4.0",
    citation=(
        "Yan, K., S. Muis, M. Irazoqui and M. Verlaan (2020). Water level change time series for the globe from 1950 "
        "to 2050 derived from reanalysis and high resolution CMIP6 climate projections. Copernicus Climate Change "
        "Service Climate Data Store, https://doi.org/10.24381/cds.a6d42d60"
    ),
    retrieved="2026-12-01",
)


def gtsm_surge_request(year: int) -> dict[str, object]:
    """
    Build the request for one year of the ERA5-forced reanalysis's daily maximum surge residual.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys, covering every month of ``year``.
    """
    return {
        "variable": ["storm_surge_residual"],
        "experiment": "reanalysis",
        "temporal_aggregation": "daily_maximum",
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "version": ["v3"],
    }


def transform_surge_months(months: Iterable[xr.Dataset]) -> xr.DataArray:
    """
    Join one year's monthly files into one series per station.

    Parameters
    ----------
    months : iterable of Dataset
        The monthly files of one archive, in any order, each holding ``surge`` along ``time`` and ``stations``.

    Returns
    -------
    surge : DataArray
        Daily maximum surge residual in meters, along ``time`` and ``stations``, sorted by time.
        ``station_x_coordinate`` and ``station_y_coordinate`` give each station's longitude and latitude.
    """
    return xr.concat(
        [month["surge"].load() for month in months], dim="time", coords="different", compat="equals", join="exact"
    ).sortby("time")


def load_gtsm_surge(year: int, cache_dir: Path, *, force_reload: bool = False) -> xr.DataArray:
    """
    Load one year of daily maximum storm surge at GTSM's output points, along the coasts and on an open-ocean grid.

    The archive is requested from the Copernicus Climate Data Store into ``gtsm/`` under ``cache_dir``, which needs a
    key in ``~/.cdsapirc`` and the dataset's license accepted on its page. The archive is read where it lies on every
    call. A year of every station is too large to keep a second copy of.

    Parameters
    ----------
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Request the year again. Default False.

    Returns
    -------
    surge : DataArray
        See :func:`transform_surge_months`.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.gtsm import load_gtsm_surge

        surge = load_gtsm_surge(2005, Path("data"))
    """
    if not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f"GTSM's reanalysis covers {FIRST_YEAR} to {LAST_YEAR}, not {year}")

    archive = retrieve(
        GTSM_DATASET,
        gtsm_surge_request(year),
        cache_dir / FOLDER / f"surge_daily_maximum_{year}.zip",
        force=force_reload,
    )
    with zipfile.ZipFile(archive) as members, contextlib.ExitStack() as opened:
        months = [
            opened.enter_context(xr.open_dataset(io.BytesIO(members.read(name)), engine="h5netcdf"))
            for name in sorted(members.namelist())
        ]
        return transform_surge_months(months)
