from collections.abc import Iterable
from pathlib import Path

import xarray as xr

from climate_risk.data.cmip6_monthly import load_monthly

VARIABLE = "near_surface_air_temperature"
SHORT_NAME = "tas"
KELVIN = 273.15


def transform_cmip6_temperature(field: xr.DataArray) -> xr.DataArray:
    """
    Convert monthly air temperature from kelvin to degrees Celsius.

    Parameters
    ----------
    field : DataArray
        Temperature in kelvin, as :func:`~climate_risk.data.cmip6_monthly.monthly_pieces` reads it.

    Returns
    -------
    temperature : DataArray
        The same field in degrees Celsius as float32, named ``temperature``.
    """
    temperature = (field - KELVIN).astype("float32").rename("temperature")
    temperature.attrs = {"long_name": "Near-surface air temperature", "units": "degC"}

    return temperature


def load_cmip6_temperature(
    model: str, experiment: str, years: Iterable[int], cache_dir: Path, *, force_reload: bool = False
) -> xr.DataArray:
    """
    Load the monthly near-surface air temperature of one CMIP6 model under one experiment, for the years asked.

    The years are requested from the Copernicus Climate Data Store into ``cmip6_monthly/`` under ``cache_dir``, which
    needs a key in ``~/.cdsapirc`` and the dataset's license accepted on its page. The field is global on the model's
    own grid, and the models deliver 12 months a year for the years asked, so ask for the years needed and not the
    whole run.

    Parameters
    ----------
    model : str
        The model's name as the dataset's form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        ``historical`` for the years to 2014, or a scenario (``ssp1_2_6``, ``ssp2_4_5``, ``ssp3_7_0``, ``ssp5_8_5``)
        for the years from 2015.
    years : iterable of int
        The calendar years.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Request the years again. Default False.

    Returns
    -------
    temperature : DataArray
        Monthly means in degrees Celsius along ``time``, ``latitude`` and ``longitude``, with ``year`` and ``month``
        as coordinates along ``time``. Longitude runs from -180 to 180.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.cmip6_monthly import yearly_mean
        from climate_risk.data.cmip6_temperature import load_cmip6_temperature

        monthly = load_cmip6_temperature("access_cm2", "historical", range(2005, 2015), Path("data"))
        yearly = yearly_mean(monthly)
    """
    return load_monthly(
        transform_cmip6_temperature, VARIABLE, SHORT_NAME, model, experiment, years, cache_dir, force_reload
    )
