import tempfile
import zipfile

from pathlib import Path

import xarray as xr

from climate_risk.data.cmip6_time import year_and_month
from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

RX5DAY_DATASET = "sis-extreme-indices-cmip6"
VARIABLE = "maximum_5_day_precipitation"
EXPERIMENTS = ("historical", "ssp1_2_6", "ssp2_4_5", "ssp3_7_0", "ssp5_8_5")

# One file per model, experiment, member and version, so the files get a directory of their own.
FOLDER = "cmip6_rx5day"

CMIP6_RX5DAY = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{RX5DAY_DATASET}",
    license="CMIP6 indicators dataset licence (CICERO)",
    citation=(
        "Copernicus Climate Change Service, Climate Data Store (2022). Climate extreme indices and heat stress "
        "indicators derived from CMIP6 global climate projections. Copernicus Climate Change Service (C3S) Climate "
        "Data Store (CDS), https://doi.org/10.24381/cds.776e08bd"
    ),
    retrieved="2026-12-02",
)


def cmip6_rx5day_request(
    model: str, experiment: str, *, member: str = "r1i1p1f1", version: str = "2_0"
) -> dict[str, object]:
    """
    Build the request for one model's yearly Rx5day under one experiment.

    Parameters
    ----------
    model : str
        The model's name as the dataset's form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        One of ``EXPERIMENTS``.
    member : str, optional
        Ensemble member. Default ``r1i1p1f1``.
    version : str, optional
        Version of the model's files, such as ``2_0``. Which models have which versions is listed in the dataset's
        form, and a combination that is not listed is refused by the Data Store. Default ``2_0``.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys. The period is the one the dataset holds for the experiment, from
        1850 to 2014 for the historical run and from 2015 to 2100 for a scenario.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"The experiment is one of {', '.join(EXPERIMENTS)}, not {experiment!r}")

    return {
        "variable": [VARIABLE],
        "product_type": ["base_independent"],
        "model": [model],
        "ensemble_member": [member],
        "experiment": [experiment],
        "temporal_aggregation": ["yearly"],
        "period": ["1850_2014" if experiment == "historical" else "2015_2100"],
        "version": [version],
    }


def transform_cmip6_rx5day(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the yearly Rx5day from one model's file, in millimeters.

    Parameters
    ----------
    raw : Dataset
        The model's file, opened with ``decode_times=False``, holding ``rx5dayETCCDI`` along ``time``, ``lat`` and
        ``lon``. The models keep their own calendars, so the time axis is read by :func:`year_and_month`.

    Returns
    -------
    rx5day : DataArray
        The largest total over five consecutive days of each year in mm along ``year``, ``latitude`` and
        ``longitude``, with latitude and longitude ascending and longitude from -180 to 180.
    """
    time = raw["time"]
    years, _ = year_and_month(time.to_numpy(), str(time.attrs["units"]), str(time.attrs.get("calendar", "standard")))
    field = raw["rx5dayETCCDI"].rename({"lat": "latitude", "lon": "longitude", "time": "year"})
    field = field.assign_coords(year=years, longitude=((field["longitude"] + 180) % 360) - 180)
    field = field.drop_vars([name for name in field.coords if name not in field.dims])

    rx5day = field.sortby("longitude").sortby("latitude").astype("float32").rename("rx5day")
    rx5day.attrs = {"long_name": "Largest five-day precipitation total", "units": "mm"}

    return rx5day


def load_cmip6_rx5day(
    model: str,
    experiment: str,
    cache_dir: Path,
    *,
    member: str = "r1i1p1f1",
    version: str = "2_0",
    force_reload: bool = False,
) -> xr.DataArray:
    """
    Load one CMIP6 model's yearly Rx5day, the largest five-day precipitation total of each year, for one experiment.

    The model's whole run for the experiment is requested from the Copernicus Climate Data Store into
    ``cmip6_rx5day/`` under ``cache_dir``, which needs a key in ``~/.cdsapirc`` and the dataset's license accepted on
    its page. The run is global, 1850 to 2014 for ``historical`` and 2015 to 2100 for a scenario, so a time series
    across the two is two calls.

    Parameters
    ----------
    model : str
        The model's name as the dataset's form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        One of ``EXPERIMENTS``.
    cache_dir : Path
        Directory the source caches live under.
    member : str, optional
        Ensemble member. Default ``r1i1p1f1``.
    version : str, optional
        Version of the model's files. Default ``2_0``.
    force_reload : bool, optional
        Request the run again. Default False.

    Returns
    -------
    rx5day : DataArray
        See :func:`transform_cmip6_rx5day`.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.cmip6_rx5day import load_cmip6_rx5day

        past = load_cmip6_rx5day("access_cm2", "historical", Path("data"))
        future = load_cmip6_rx5day("access_cm2", "ssp2_4_5", Path("data"))
    """
    request = cmip6_rx5day_request(model, experiment, member=member, version=version)
    archive = retrieve(
        RX5DAY_DATASET,
        request,
        cache_dir / FOLDER / f"{model}_{experiment}_{member}_v{version}.zip",
        force=force_reload,
    )
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as scratch:
        (name,) = [member_name for member_name in bundle.namelist() if member_name.endswith(".nc")]
        bundle.extract(name, scratch)
        with xr.open_dataset(Path(scratch) / name, decode_times=False, engine="h5netcdf") as raw:
            return transform_cmip6_rx5day(raw).load()
