from pathlib import Path

import numpy as np
import xarray as xr

from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

ERA5_MONTHLY_DATASET = "reanalysis-era5-single-levels-monthly-means"
FIRST_YEAR = 1940

# The names the dataset's form gives the variables, and the names the files use for them.
SHORT_NAMES = {"total_precipitation": "tp", "2m_temperature": "t2m"}

# One file per variable and year, so the files get a directory of their own.
FOLDER = "era5_monthly"

ERA5_MONTHLY = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{ERA5_MONTHLY_DATASET}",
    license="CC-BY 4.0",
    citation=(
        "Hersbach, H., Bell, B., Berrisford, P., Biavati, G., Horanyi, A., Munoz Sabater, J., Nicolas, J., Peubey, C., "
        "Radu, R., Rozum, I., Schepers, D., Simmons, A., Soci, C., Dee, D., Thepaut, J-N. (2023). ERA5 monthly "
        "averaged data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data "
        "Store (CDS), https://doi.org/10.24381/cds.f17050d7"
    ),
    retrieved="2026-12-09",
)


def era5_monthly_request(variable: str, year: int) -> dict[str, object]:
    """
    Build the request for one year of the monthly means of one variable, for the whole globe.

    Parameters
    ----------
    variable : str
        The variable's name as the dataset's form spells it, one of the keys of ``SHORT_NAMES``.
    year : int
        Calendar year, from ``FIRST_YEAR`` on.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys.
    """
    if variable not in SHORT_NAMES:
        raise ValueError(f"The variable is one of {', '.join(SHORT_NAMES)}, not {variable!r}")

    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": [variable],
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def transform_era5_monthly(raw: xr.Dataset, short_name: str) -> xr.DataArray:
    """
    Take one variable from one year's file, on longitudes from -180 to 180.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``short_name`` along ``valid_time``, ``latitude`` and ``longitude``, with longitude
        from 0 to 360.
    short_name : str
        The variable's name inside the file, ``tp`` or ``t2m``.

    Returns
    -------
    months : DataArray
        The variable as published, a monthly mean along ``valid_time``, ``latitude`` and ``longitude``: ``tp`` in
        meters of water per day and ``t2m`` in kelvin at 2 m. Latitude runs from north to south and longitude from
        -180 to 180. ``valid_time`` is the first of the month, at 06:00 for ``tp`` and at 00:00 for ``t2m``.
    """
    # Wrapping 0.25 degree centers leaves float noise, so a slice bound on a center would miss it.
    longitude = np.round(((raw["longitude"].to_numpy() + 180) % 360) - 180, 3)

    return raw[short_name].assign_coords(longitude=longitude).sortby("longitude")


def load_era5_monthly(variable: str, year: int, cache_dir: Path, *, force_reload: bool = False) -> xr.DataArray:
    """
    Load one year of ERA5 monthly means of one variable for the whole globe on a 0.25 degree grid.

    The year is requested from the Copernicus Climate Data Store into ``era5_monthly/`` under ``cache_dir``, which
    needs a key in ``~/.cdsapirc`` and the dataset's license accepted on its page. A year of one variable is a
    download of about 16 MB and 50 MB in memory as float32. The values are read from the file as they are used.

    Parameters
    ----------
    variable : str
        ``"total_precipitation"`` or ``"2m_temperature"``, as the dataset's form spells them.
    year : int
        Calendar year, from ``FIRST_YEAR`` on.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Request the year again. Default False.

    Returns
    -------
    months : DataArray
        See :func:`transform_era5_monthly`.

    Examples
    --------
    Load a year of rain and cut out Morocco, in meters per day. Latitude runs from north to south:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.era5_monthly import load_era5_monthly

        rain = load_era5_monthly("total_precipitation", 2024, Path("data"))
        morocco = rain.sel(latitude=slice(36, 27), longitude=slice(-13, -1)).load()
    """
    request = era5_monthly_request(variable=variable, year=year)
    if year < FIRST_YEAR:
        raise ValueError(f"ERA5's monthly means run from {FIRST_YEAR} onward, so there is no {year}")

    short_name = SHORT_NAMES[variable]
    path = retrieve(ERA5_MONTHLY_DATASET, request, cache_dir / FOLDER / f"{short_name}_{year}.nc", force=force_reload)

    return transform_era5_monthly(xr.open_dataset(path, engine="h5netcdf"), short_name=short_name)
