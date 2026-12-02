from pathlib import Path

import xarray as xr

from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

ERA5_LAND_DATASET = "reanalysis-era5-land-monthly-means"
FIRST_YEAR = 1950
LAST_YEAR = 2025

# One file per year, and per region when a region is asked for, so the years get a directory of their own.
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

# The names the file uses, and the names this loader gives them.
VARIABLES = {
    "volumetric_soil_water_layer_1": ("swvl1", "soil_moisture"),
    "2m_temperature": ("t2m", "temperature"),
    "total_precipitation": ("tp", "precipitation"),
    "potential_evaporation": ("pev", "potential_evaporation"),
}


def era5_land_request(year: int, area: tuple[float, float, float, float] | None = None) -> dict[str, object]:
    """
    Build the request for one year of monthly means of the four variables.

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
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": list(VARIABLES),
        "year": [str(year)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    if area is not None:
        west, south, east, north = area
        request["area"] = [north, west, south, east]

    return request


def transform_era5_land_months(raw: xr.Dataset) -> xr.Dataset:
    """
    Take the four monthly fields from one year's file, in units a reader can use.

    Parameters
    ----------
    raw : Dataset
        The year's file, holding ``swvl1``, ``t2m``, ``tp`` and ``pev`` along ``valid_time`` (or ``time``),
        ``latitude`` and ``longitude``. The file's totals are meters of water per day, averaged over the month.

    Returns
    -------
    months : Dataset
        ``soil_moisture`` in m3 of water per m3 of soil in the top 7 cm layer, ``temperature`` in degrees Celsius at
        2 m, ``precipitation`` in mm per day and ``potential_evaporation`` in mm per day, positive for water that
        would evaporate (the file counts evaporation as negative). Each is a monthly mean along ``time``,
        ``latitude`` and ``longitude``, and is NaN over the sea. Longitude runs from -180 to 180.
    """
    if "valid_time" in raw.dims:
        raw = raw.rename({"valid_time": "time"})
    longitude = raw["longitude"].to_numpy()
    if longitude.max() > 180:
        raw = raw.assign_coords(longitude=((longitude + 180) % 360) - 180)
    raw = raw.drop_vars(["expver", "number"], errors="ignore").sortby("longitude")

    fields = {
        "soil_moisture": (raw["swvl1"], 1.0, "Volume of water in the top soil layer", "m3 m-3"),
        "temperature": (raw["t2m"] - 273.15, 1.0, "Temperature at 2 m", "degC"),
        "precipitation": (raw["tp"], 1000.0, "Mean daily precipitation", "mm day-1"),
        "potential_evaporation": (-raw["pev"], 1000.0, "Mean daily potential evaporation", "mm day-1"),
    }
    months = xr.Dataset()
    for name, (field, factor, long_name, units) in fields.items():
        months[name] = (field * factor).astype("float32")
        months[name].attrs = {"long_name": long_name, "units": units}

    return months


def load_era5_land_monthly(
    year: int,
    cache_dir: Path,
    *,
    area: tuple[float, float, float, float] | None = None,
    force_reload: bool = False,
) -> xr.Dataset:
    """
    Load one year of ERA5-Land monthly means on a 0.1 degree grid, for the globe or one region.

    The year is requested from the Copernicus Climate Data Store into ``era5_land/`` under ``cache_dir``, which needs
    a key in ``~/.cdsapirc`` and the dataset's license accepted on its page. The globe is a large request, so pass
    ``area`` for a region.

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
    months : Dataset
        See :func:`transform_era5_land_months`.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.era5_land import load_era5_land_monthly

        months = load_era5_land_monthly(2005, Path("data"), area=(-96, 25, -80, 36))
        rain = months["precipitation"]
    """
    if not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f"ERA5-Land's monthly means are loaded for {FIRST_YEAR} to {LAST_YEAR}, not {year}")

    name = f"monthly_means_{year}"
    if area is not None:
        name += "_" + "_".join(f"{edge:g}" for edge in area)

    path = retrieve(
        ERA5_LAND_DATASET, era5_land_request(year, area), cache_dir / FOLDER / f"{name}.nc", force=force_reload
    )
    with xr.open_dataset(path, engine="h5netcdf") as raw:
        return transform_era5_land_months(raw).load()
