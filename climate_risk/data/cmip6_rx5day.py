import io
import zipfile

from pathlib import Path

import xarray as xr

from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

RX5DAY_DATASET = "sis-extreme-indices-cmip6"
VARIABLE = "maximum_5_day_precipitation"
EXPERIMENTS = ("historical", "ssp1_2_6", "ssp2_4_5", "ssp3_7_0", "ssp5_8_5")

# One file per model, experiment, member, period and version, so the files get a directory of their own.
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


def cmip6_rx5day_request(model: str, experiment: str, *, member: str, period: str, version: str) -> dict[str, object]:
    """
    Build the request for one model's yearly Rx5day under one experiment.

    Which members, periods and versions a model has is listed in the dataset's form, and a combination that is not
    listed is refused by the Data Store.

    Parameters
    ----------
    model : str
        The model's name as the dataset's form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        One of ``EXPERIMENTS``.
    member : str
        Ensemble member, such as ``r1i1p1f1``.
    period : str
        First and last year of the run's file, such as ``1850_2014`` for most historical runs and ``2015_2100`` for
        most scenarios. The historical run of ``fgoals_g3`` is ``1850_2016``.
    version : str
        Version of the model's files, such as ``2_0``.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys.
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
        "period": [period],
        "version": [version],
    }


def transform_cmip6_rx5day(raw: xr.Dataset) -> xr.DataArray:
    """
    Take the yearly Rx5day from one model's file.

    Parameters
    ----------
    raw : Dataset
        The model's file, opened with its times decoded to ``cftime`` dates, holding ``rx5dayETCCDI`` along ``time``,
        ``lat`` and ``lon``.

    Returns
    -------
    rx5day : DataArray
        ``rx5dayETCCDI``, the largest total over five consecutive days of each year, with the file's attributes and
        coordinates, along ``year``, ``lat`` and ``lon``. ``year`` is the calendar year of each stamp. ``lat`` and
        ``lon`` are ascending, and ``lon`` runs from -180 to 180.
    """
    field = raw["rx5dayETCCDI"]
    longitude = ((field["lon"].to_numpy() + 180) % 360) - 180
    field = field.assign_coords(time=field["time"].dt.year.to_numpy(), lon=("lon", longitude, field["lon"].attrs))

    return field.rename(time="year").sortby("lon").sortby("lat")


def load_cmip6_rx5day(
    model: str,
    experiment: str,
    cache_dir: Path,
    *,
    member: str,
    period: str,
    version: str,
    force_reload: bool = False,
) -> xr.DataArray:
    """
    Load one CMIP6 model's yearly Rx5day, the largest five-day precipitation total of each year, for one experiment.

    The model's whole run for the experiment is requested from the Copernicus Climate Data Store into
    ``cmip6_rx5day/`` under ``cache_dir``, which needs a key in ``~/.cdsapirc`` and the dataset's license accepted on
    its page. The run is global, and a time series across the historical run and a scenario is two calls.

    Parameters
    ----------
    model : str
        The model's name as the dataset's form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        One of ``EXPERIMENTS``.
    cache_dir : Path
        Directory the source caches live under.
    member : str
        Ensemble member. See :func:`cmip6_rx5day_request`.
    period : str
        First and last year of the run's file. See :func:`cmip6_rx5day_request`.
    version : str
        Version of the model's files. See :func:`cmip6_rx5day_request`.
    force_reload : bool, optional
        Request the run again. Default False.

    Returns
    -------
    rx5day : DataArray
        See :func:`transform_cmip6_rx5day`.

    Examples
    --------
    Load the historical run of one model:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.cmip6_rx5day import load_cmip6_rx5day

        past = load_cmip6_rx5day(
            "access_cm2", "historical", Path("data"), member="r1i1p1f1", period="1850_2014", version="2_0"
        )
    """
    request = cmip6_rx5day_request(model, experiment, member=member, period=period, version=version)
    archive = retrieve(
        RX5DAY_DATASET,
        request,
        cache_dir / FOLDER / f"{model}_{experiment}_{member}_{period}_v{version}.zip",
        force=force_reload,
    )
    with zipfile.ZipFile(archive) as bundle:
        (entry,) = [name for name in bundle.namelist() if name.endswith(".nc")]
        content = io.BytesIO(bundle.read(entry))
    with xr.open_dataset(content, engine="h5netcdf", decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as raw:
        return transform_cmip6_rx5day(raw).load()
