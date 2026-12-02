"""
CMIP6 near-surface air temperature from the Copernicus CDS, reduced to yearly global means or yearly fields.

Dataset ``projections-cmip6`` (monthly). It offers one ensemble member per model and has no member key; the member
actually delivered is in each file name. Only (model, experiment) pairs listed in the dataset's constraint list are
requested.
"""

import tempfile
import zipfile

from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import requests
import xarray as xr

DATASET = "projections-cmip6"
CATALOGUE = f"https://cds.climate.copernicus.eu/api/catalogue/v1/collections/{DATASET}"
VARIABLE = "near_surface_air_temperature"
HISTORICAL_YEARS = tuple(range(1995, 2015))
SCENARIO_YEARS = (*range(2041, 2061), *range(2081, 2101))
MONTHS = [f"{month:02d}" for month in range(1, 13)]


def fetch_constraints() -> list[dict[str, Any]]:
    """The dataset's list of valid request combinations (public, no key needed)."""
    response = requests.get(f"{CATALOGUE}/constraints.json", timeout=60)
    response.raise_for_status()
    return list(response.json())


def plan_requests(
    constraints: list[dict[str, Any]], wanted: Iterable[tuple[str, str]]
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """
    One request per wanted (model, experiment) pair that the catalogue offers.

    Parameters
    ----------
    constraints : list of dict
        From :func:`fetch_constraints`.
    wanted : iterable of (str, str)
        Pairs of CDS model and experiment names.

    Returns
    -------
    requests : list of dict
        CDS request bodies.
    missing : list of (str, str)
        Wanted pairs the catalogue does not offer for every year needed.
    """
    offered: dict[tuple[str, str], set[int]] = {}
    for block in constraints:
        if VARIABLE not in block.get("variable", []) or "monthly" not in block.get("temporal_resolution", []):
            continue
        for model in block["model"]:
            for experiment in block["experiment"]:
                offered.setdefault((model, experiment), set()).update(int(year) for year in block["year"])

    plan, missing = [], []
    for model, experiment in sorted(set(wanted)):
        years = HISTORICAL_YEARS if experiment == "historical" else SCENARIO_YEARS
        if not set(years) <= offered.get((model, experiment), set()):
            missing.append((model, experiment))
            continue
        plan.append(
            {
                "temporal_resolution": "monthly",
                "experiment": experiment,
                "variable": VARIABLE,
                "model": model,
                "year": [str(year) for year in years],
                "month": MONTHS,
            }
        )

    return plan, missing


def raw_directory(cache_dir: Path) -> Path:
    """Where the downloads go (git-ignored)."""
    return cache_dir / "raw" / "covariates" / "cmip6_tas"


_FIXED_YEAR_DAYS = {"360_day": 360, "365_day": 365, "noleap": 365, "366_day": 366, "all_leap": 366}


def years_of(time: np.ndarray, units: str, calendar: str) -> np.ndarray:
    """
    Calendar year of each time stamp, computed here because several CMIP6 calendars need an extra library otherwise.

    Parameters
    ----------
    time : array
        Offsets in days.
    units : str
        ``days since YYYY-MM-DD``, optionally with a clock time.
    calendar : str
        The CF calendar name.
    """
    unit, _, reference = units.partition(" since ")
    if unit != "days":
        raise ValueError(f"Only day offsets are read, got {units!r}.")
    year, month, day = (int(part) for part in reference.split()[0].split("T")[0].split("-"))
    offsets = np.asarray(time, dtype="float64")
    if calendar in _FIXED_YEAR_DAYS:
        length = _FIXED_YEAR_DAYS[calendar]
        into_year = date(2001, month, day).timetuple().tm_yday - 1 if length != 360 else (month - 1) * 30 + day - 1
        return year + np.floor((offsets + into_year) / length).astype(int)
    start = np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", "D")
    stamps = start + np.floor(offsets).astype("timedelta64[D]")

    return stamps.astype("datetime64[Y]").astype(int) + 1970


def global_mean(field: xr.DataArray, years: np.ndarray) -> xr.DataArray:
    """
    Area-weighted global mean per calendar year of a monthly (time, lat, lon) field, months weighted equally.

    Parameters
    ----------
    field : DataArray
        Monthly values with dims ``time``, ``lat`` and ``lon``.
    years : array
        The calendar year of each time step.

    Returns
    -------
    series : DataArray
        One value per ``year``. Years with other than twelve months raise.
    """
    weights = xr.DataArray(np.cos(np.radians(field["lat"].to_numpy())), coords={"lat": field["lat"]}, dims="lat")
    monthly = field.weighted(weights).mean(("lat", "lon")).assign_coords(year=("time", years))
    counts = np.unique(years, return_counts=True)[1]
    if not (counts == len(MONTHS)).all():
        raise ValueError(f"Some years do not have {len(MONTHS)} months.")

    return monthly.groupby("year").mean()


def read_global_mean(archive: Path) -> tuple[str, xr.DataArray]:
    """
    The delivered file name and the yearly global mean (kelvin) of one downloaded archive.

    Parameters
    ----------
    archive : Path
        The zip file the CDS returns. Several NetCDF pieces are joined along their years.
    """
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as scratch:
        names = sorted(name for name in bundle.namelist() if name.endswith(".nc"))
        pieces = []
        for name in names:
            bundle.extract(name, scratch)
            with xr.open_dataset(Path(scratch) / name, decode_times=False) as opened:
                time = opened["time"]
                years = years_of(time.to_numpy(), str(time.attrs["units"]), str(time.attrs.get("calendar", "standard")))
                pieces.append(global_mean(opened["tas"].load(), years))
    series = xr.concat(pieces, dim="year").sortby("year")
    if len(np.unique(series["year"])) != series.sizes["year"]:
        raise ValueError(f"{archive.name}: the same year appears in two pieces.")

    return Path(names[0]).name, series


def annual_field(field: xr.DataArray, years: np.ndarray) -> xr.DataArray:
    """
    Yearly means of a monthly (time, lat, lon) field, months weighted equally.

    Parameters
    ----------
    field : DataArray
        Monthly values with dims ``time``, ``lat`` and ``lon`` (longitude in either convention).
    years : array
        The calendar year of each time step.

    Returns
    -------
    yearly : DataArray
        Dims ``year``, ``latitude`` and ``longitude`` (-180..180), both ascending. Years with other than twelve months
        raise.
    """
    counts = np.unique(years, return_counts=True)[1]
    if not (counts == len(MONTHS)).all():
        raise ValueError(f"Some years do not have {len(MONTHS)} months.")
    yearly = field.assign_coords(year=("time", years)).groupby("year").mean("time")
    yearly = yearly.rename({"lat": "latitude", "lon": "longitude"})
    yearly = yearly.assign_coords(longitude=((yearly["longitude"] + 180) % 360) - 180)

    return yearly.sortby("longitude").sortby("latitude").transpose("year", "latitude", "longitude")


def read_annual_field(archive: Path) -> tuple[str, xr.DataArray]:
    """
    The delivered file name and the yearly temperature field (kelvin) of one downloaded archive.

    Parameters
    ----------
    archive : Path
        The zip file the CDS returns. Several NetCDF pieces are joined along their years.
    """
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as scratch:
        names = sorted(name for name in bundle.namelist() if name.endswith(".nc"))
        pieces = []
        for name in names:
            bundle.extract(name, scratch)
            with xr.open_dataset(Path(scratch) / name, decode_times=False) as opened:
                time = opened["time"]
                years = years_of(time.to_numpy(), str(time.attrs["units"]), str(time.attrs.get("calendar", "standard")))
                field = opened["tas"].load()
                pieces.append(annual_field(field.drop_vars([c for c in field.coords if c not in field.dims]), years))
    joined = xr.concat(pieces, dim="year").sortby("year")
    if len(np.unique(joined["year"])) != joined.sizes["year"]:
        raise ValueError(f"{archive.name}: the same year appears in two pieces.")

    return Path(names[0]).name, joined
