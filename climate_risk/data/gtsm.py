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

# The names the dataset's form gives the variables, and the names the files use for them.
SHORT_NAMES = {"storm_surge_residual": "surge", "total_water_level": "waterlevel"}

# One archive per variable and year, so the archives get a directory of their own.
FOLDER = "gtsm"

GTSM = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{GTSM_DATASET}",
    license="CC-BY 4.0",
    citation=(
        "Yan, K., S. Muis, M. Irazoqui and M. Verlaan (2020). Water level change time series for the globe from 1950 "
        "to 2050 derived from reanalysis and high resolution CMIP6 climate projections. Copernicus Climate Change "
        "Service Climate Data Store, https://doi.org/10.24381/cds.a6d42d60"
    ),
    retrieved="2026-12-01",
)


def gtsm_request(variable: str, year: int) -> dict[str, object]:
    """
    Build the request for one year of the ERA5-forced reanalysis's daily maximum of one variable.

    Parameters
    ----------
    variable : str
        The variable's name as the dataset's form spells it, one of the keys of ``SHORT_NAMES``.
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys, covering every month of ``year``.
    """
    if variable not in SHORT_NAMES:
        raise ValueError(f"The variable is one of {', '.join(SHORT_NAMES)}, not {variable!r}")

    return {
        "variable": [variable],
        "experiment": "reanalysis",
        "temporal_aggregation": "daily_maximum",
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "version": ["v3"],
    }


def transform_gtsm_months(months: Iterable[xr.Dataset], short_name: str) -> xr.DataArray:
    """
    Join one year's monthly files into one series per station.

    Parameters
    ----------
    months : iterable of Dataset
        The monthly files of one archive, in any order, each holding ``short_name`` along ``time`` and ``stations``.
    short_name : str
        The variable's name inside the files, ``surge`` or ``waterlevel``.

    Returns
    -------
    level : DataArray
        The daily maximum in meters, along ``time`` and ``stations``, sorted by time. ``surge`` is the residual left
        when the tide is taken out. ``waterlevel`` is the total still-water level, tide, surge and mean sea level
        together. ``station_x_coordinate`` and ``station_y_coordinate`` give each
        station's longitude and latitude.
    """
    return xr.concat(
        [month[short_name].load() for month in months], dim="time", coords="different", compat="equals", join="exact"
    ).sortby("time")


def load_gtsm(variable: str, year: int, cache_dir: Path, *, force_reload: bool = False) -> xr.DataArray:
    """
    Load one year of one daily maximum water level at GTSM's output points, along the coasts and on an open-ocean grid.

    The archive is requested from the Copernicus Climate Data Store into ``gtsm/`` under ``cache_dir``, which needs a
    key in ``~/.cdsapirc`` and the dataset's license accepted on its page. A year of one variable is about 20 MB. The
    archive is read where it lies on every call.

    Parameters
    ----------
    variable : str
        ``"storm_surge_residual"`` or ``"total_water_level"``, as the dataset's form spells them.
    year : int
        Calendar year, from ``FIRST_YEAR`` to ``LAST_YEAR``.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Request the year again. Default False.

    Returns
    -------
    level : DataArray
        See :func:`transform_gtsm_months`.

    Examples
    --------
    One year of the surge residual, then of the total water level:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.gtsm import load_gtsm

        surge = load_gtsm("storm_surge_residual", 2005, Path("data"))
        water_level = load_gtsm("total_water_level", 2005, Path("data"))
    """
    request = gtsm_request(variable=variable, year=year)
    if not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f"GTSM's reanalysis covers {FIRST_YEAR} to {LAST_YEAR}, not {year}")

    short_name = SHORT_NAMES[variable]
    archive = retrieve(
        GTSM_DATASET, request, cache_dir / FOLDER / f"{short_name}_daily_maximum_{year}.zip", force=force_reload
    )
    with zipfile.ZipFile(archive) as members, contextlib.ExitStack() as opened:
        months = [
            opened.enter_context(xr.open_dataset(io.BytesIO(members.read(name)), engine="h5netcdf"))
            for name in sorted(members.namelist())
        ]
        return transform_gtsm_months(months, short_name=short_name)
