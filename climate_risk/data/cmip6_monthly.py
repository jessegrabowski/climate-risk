import contextlib
import io
import zipfile

from collections.abc import Iterable
from pathlib import Path

import xarray as xr

from climate_risk.data.cache import builder_fingerprint, cached, netcdf_cftime_array
from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

CMIP6_DATASET = "projections-cmip6"
EXPERIMENTS = ("historical", "ssp1_2_6", "ssp2_4_5", "ssp3_7_0", "ssp5_8_5")

# The names the dataset's form gives the variables, and the names the files use.
SHORT_NAMES = {"near_surface_air_temperature": "tas", "precipitation": "pr"}

# One archive and one joined array per variable, model and experiment, so the files get a directory of their own.
FOLDER = "cmip6_monthly"

CMIP6_MONTHLY = ApiSource(
    url=f"https://cds.climate.copernicus.eu/datasets/{CMIP6_DATASET}",
    license="CMIP6 - Data Access - Terms of Use",
    citation=(
        "Copernicus Climate Change Service, Climate Data Store (2021). CMIP6 climate projections. Copernicus Climate "
        "Change Service (C3S) Climate Data Store (CDS), https://doi.org/10.24381/cds.c866074c"
    ),
    retrieved="2026-12-02",
)


def cmip6_monthly_request(variable: str, model: str, experiment: str) -> dict[str, object]:
    """
    Build the request for the whole run of the monthly means of one variable from one model under one experiment.

    Parameters
    ----------
    variable : str
        The variable's name as the dataset's form spells it, one of the keys of ``SHORT_NAMES``.
    model : str
        The model's name as the form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        One of ``EXPERIMENTS``.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys, for 1850 to 2014 of the historical run or 2015 to 2100 of a
        scenario. The dataset delivers one ensemble member per model, and the member is named in the file it returns.
    """
    if variable not in SHORT_NAMES:
        raise ValueError(f"The variable is one of {', '.join(SHORT_NAMES)}, not {variable!r}")
    if experiment not in EXPERIMENTS:
        raise ValueError(f"The experiment is one of {', '.join(EXPERIMENTS)}, not {experiment!r}")

    years = range(1850, 2015) if experiment == "historical" else range(2015, 2101)

    return {
        "temporal_resolution": "monthly",
        "experiment": experiment,
        "variable": variable,
        "model": model,
        "year": [str(year) for year in years],
        "month": [f"{month:02d}" for month in range(1, 13)],
    }


def transform_cmip6_monthly(pieces: Iterable[xr.Dataset], short_name: str) -> xr.DataArray:
    """
    Join the files of one run, one for each stretch of years, into one series of months.

    Parameters
    ----------
    pieces : iterable of Dataset
        The files, in any order, each opened with its times decoded to ``cftime`` dates and holding ``short_name``
        along ``time``, ``lat`` and ``lon``.
    short_name : str
        The variable's name inside the files, such as ``tas``.

    Returns
    -------
    field : DataArray
        The variable with the files' units, attributes and coordinates along ``time``, ``lat`` and ``lon``, sorted
        along each, with ``lon`` from -180 to 180. ``time`` holds dates on the model's own calendar. The attributes
        are the variable's and the files' own, such as ``variant_label`` naming the ensemble member, less any that
        differ between the files.
    """
    joined = xr.concat(
        [piece[short_name].assign_attrs(piece.attrs | piece[short_name].attrs) for piece in pieces],
        dim="time",
        coords="different",
        compat="equals",
        join="exact",
        combine_attrs="drop_conflicts",
    )
    if not joined.indexes["time"].is_unique:
        raise ValueError("Some month appears in two files")

    longitude = ((joined["lon"].to_numpy() + 180) % 360) - 180
    joined = joined.assign_coords(lon=("lon", longitude, joined["lon"].attrs))

    return joined.sortby("time").sortby("lon").sortby("lat")


def load_cmip6_monthly(
    variable: str, model: str, experiment: str, cache_dir: Path, *, force_reload: bool = False
) -> xr.DataArray:
    """
    Load the whole run of the monthly means of one variable from one CMIP6 model under one experiment.

    The run is requested from the Copernicus Climate Data Store into ``cmip6_monthly/`` under ``cache_dir``, which
    needs a key in ``~/.cdsapirc`` and the dataset's license accepted on its page. The joined series is stored beside
    the archive, and a changed request needs ``force_reload=True`` because the archive is reused. The historical run
    from ``access_cm2`` is a download of about 150 MB for air temperature and 200 MB for precipitation, and either is
    about 220 MB in memory. The field is global on the model's own grid. The first call holds it in memory, and a later
    call reads the values from the stored series as they are used, so select the years and region before loading.

    Parameters
    ----------
    variable : str
        ``near_surface_air_temperature``, which the files call ``tas`` and give in kelvin, or ``precipitation``, which
        they call ``pr`` and give as a flux in kg of water per m2 per second.
    model : str
        The model's name as the dataset's form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        ``historical`` for 1850 to 2014, or a scenario (``ssp1_2_6``, ``ssp2_4_5``, ``ssp3_7_0``, ``ssp5_8_5``) for
        2015 to 2100.
    cache_dir : Path
        Directory the source caches live under.
    force_reload : bool, optional
        Request the run again. Default False.

    Returns
    -------
    field : DataArray
        See :func:`transform_cmip6_monthly`.

    Examples
    --------
    Load a run, take ten years of it and total each month in mm, since a kilogram of water per square meter is a
    millimeter of depth:

    .. code-block:: python

        from pathlib import Path

        from climate_risk.data.cmip6_monthly import load_cmip6_monthly

        run = load_cmip6_monthly(
            variable="precipitation",
            model="access_cm2",
            experiment="historical",
            cache_dir=Path("data"),
        )
        recent = run.sel(time=slice("2005", "2014"))
        totals = recent * 86400 * recent["time"].dt.days_in_month
    """
    request = cmip6_monthly_request(variable=variable, model=model, experiment=experiment)
    short_name = SHORT_NAMES[variable]
    name = f"{variable}_{model}_{experiment}"

    def build() -> xr.DataArray:
        archive = retrieve(CMIP6_DATASET, request, cache_dir / FOLDER / f"{name}.zip", force=force_reload)
        decoder = xr.coders.CFDatetimeCoder(use_cftime=True)
        with zipfile.ZipFile(archive) as bundle, contextlib.ExitStack() as opened:
            pieces = [
                opened.enter_context(
                    xr.open_dataset(io.BytesIO(bundle.read(entry)), engine="h5netcdf", decode_times=decoder)
                )
                for entry in bundle.namelist()
                if entry.endswith(".nc")
            ]
            if not pieces:
                raise ValueError(f"{archive.name} holds no NetCDF file")
            return transform_cmip6_monthly(pieces, short_name).load()

    reading = builder_fingerprint(build, transform_cmip6_monthly, netcdf_cftime_array)

    return cached(
        cache_dir / FOLDER, name, build, netcdf_cftime_array(), params={"reading": reading}, force=force_reload
    )
