import tempfile
import zipfile

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import xarray as xr

from climate_risk.data.cmip6_time import year_and_month
from climate_risk.data.copernicus import retrieve
from climate_risk.data.source import ApiSource

CMIP6_DATASET = "projections-cmip6"
EXPERIMENTS = ("historical", "ssp1_2_6", "ssp2_4_5", "ssp3_7_0", "ssp5_8_5")

# One file per variable, model, experiment and run of years, so the files get a directory of their own.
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


def cmip6_monthly_request(variable: str, model: str, experiment: str, years: Iterable[int]) -> dict[str, object]:
    """
    Build the request for the monthly means of one variable from one model under one experiment.

    Parameters
    ----------
    variable : str
        The variable's name as the dataset's form spells it, such as ``near_surface_air_temperature``.
    model : str
        The model's name as the form spells it, in lower case, such as ``access_cm2``.
    experiment : str
        One of ``EXPERIMENTS``.
    years : iterable of int
        The calendar years. The historical run ends in 2014 and the scenarios start in 2015, and the dataset refuses a
        year outside the experiment's.

    Returns
    -------
    request : dict
        The request in the dataset's own form keys. The dataset delivers one ensemble member per model, and the member
        is named in the file it returns.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"The experiment is one of {', '.join(EXPERIMENTS)}, not {experiment!r}")

    return {
        "temporal_resolution": "monthly",
        "experiment": experiment,
        "variable": variable,
        "model": model,
        "year": [str(year) for year in sorted(set(years))],
        "month": [f"{month:02d}" for month in range(1, 13)],
    }


def year_ranges(years: Iterable[int]) -> str:
    """Name a set of years by its runs, so that 2041 to 2060 and 2081 to 2100 is ``2041-2060_2081-2100``."""
    ordered = sorted(set(years))
    runs: list[list[int]] = []
    for year in ordered:
        if runs and year == runs[-1][1] + 1:
            runs[-1][1] = year
        else:
            runs.append([year, year])

    return "_".join(str(start) if start == end else f"{start}-{end}" for start, end in runs)


def monthly_pieces(archive: Path, short_name: str) -> xr.DataArray:
    """
    Read the files in an archive the Data Store returned, one for each stretch of years, as one series of months.

    Parameters
    ----------
    archive : Path
        The zip file the request returned.
    short_name : str
        The variable's name inside the files, such as ``tas``.

    Returns
    -------
    field : DataArray
        The variable in the file's own units along ``time`` (a running month number), ``latitude`` and ``longitude``,
        with latitude and longitude ascending and longitude from -180 to 180. ``year`` and ``month`` are coordinates
        along ``time``. A month that appears twice raises.
    """
    pieces = []
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as scratch:
        for name in sorted(name for name in bundle.namelist() if name.endswith(".nc")):
            bundle.extract(name, scratch)
            with xr.open_dataset(Path(scratch) / name, decode_times=False, engine="h5netcdf") as raw:
                time = raw["time"]
                years, months = year_and_month(
                    time.to_numpy(), str(time.attrs["units"]), str(time.attrs.get("calendar", "standard"))
                )
                field = raw[short_name].load()
            field = field.drop_vars([name for name in field.coords if name not in field.dims])
            pieces.append(field.assign_coords(time=years * 12 + months - 1))
    if not pieces:
        raise ValueError(f"{archive.name} holds no NetCDF file")

    joined = xr.concat(pieces, dim="time").sortby("time")
    stamps = joined["time"].to_numpy()
    if len(np.unique(stamps)) != len(stamps):
        raise ValueError(f"{archive.name}: some month appears in two files")

    joined = joined.rename({"lat": "latitude", "lon": "longitude"})
    joined = joined.assign_coords(
        longitude=((joined["longitude"] + 180) % 360) - 180,
        year=("time", stamps // 12),
        month=("time", stamps % 12 + 1),
    )

    return joined.sortby("longitude").sortby("latitude").transpose("time", "latitude", "longitude")


def load_monthly(
    transform: Callable[[xr.DataArray], xr.DataArray],
    variable: str,
    short_name: str,
    model: str,
    experiment: str,
    years: Iterable[int],
    cache_dir: Path,
    force_reload: bool,
) -> xr.DataArray:
    """Request and read the monthly means of one variable, then convert its units with ``transform``."""
    wanted = sorted(set(years))
    name = f"{variable}_{model}_{experiment}_{year_ranges(wanted)}.zip"
    archive = retrieve(
        CMIP6_DATASET,
        cmip6_monthly_request(variable, model, experiment, wanted),
        cache_dir / FOLDER / name,
        force=force_reload,
    )

    return transform(monthly_pieces(archive, short_name))


def yearly_mean(monthly: xr.DataArray) -> xr.DataArray:
    """
    Average the months of each calendar year, months weighted equally.

    Parameters
    ----------
    monthly : DataArray
        A series from one of the CMIP6 loaders, with ``year`` along ``time``.

    Returns
    -------
    yearly : DataArray
        The mean over each year's twelve months along ``year``. A year with other than twelve months raises.
    """
    counts = np.unique(monthly["year"].to_numpy(), return_counts=True)[1]
    if (counts != 12).any():
        raise ValueError("Some year does not have twelve months")

    return monthly.groupby("year").mean("time")
