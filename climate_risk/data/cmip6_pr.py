"""
CMIP6 monthly precipitation from the Copernicus CDS (dataset ``projections-cmip6``).

The ETCCDI index dataset has no standardized precipitation index, so one is built from these monthly totals. One
ensemble member per model is offered; only (model, experiment) pairs with every year needed are requested.
"""

import tempfile
import zipfile

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from climate_risk.data.cmip6_tas import MONTHS, years_of

VARIABLE = "precipitation"
# One year before each window, so that the first 12-month total of the window exists.
HISTORICAL_YEARS = tuple(range(1994, 2015))
SCENARIO_YEARS = (*range(2040, 2061), *range(2080, 2101))
SECONDS_PER_DAY = 86400.0
_MONTH_DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def plan_requests(
    constraints: list[dict[str, Any]], wanted: Iterable[tuple[str, str]]
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """
    One request per wanted (model, experiment) pair that the catalogue offers.

    Parameters
    ----------
    constraints : list of dict
        From :func:`climate_risk.data.cmip6_tas.fetch_constraints`.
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
    return cache_dir / "raw" / "covariates" / "cmip6_pr"


def read_monthly(archive: Path) -> xr.DataArray:
    """
    Monthly precipitation totals (mm) of one downloaded archive.

    Parameters
    ----------
    archive : Path
        The zip file the CDS returns. Several NetCDF pieces are joined in time order.

    Returns
    -------
    totals : DataArray
        Dims ``time`` (running month number, ``year * 12 + month - 1``), ``latitude`` and ``longitude`` (-180..180),
        all ascending. Months are given the lengths of a standard calendar (February 28.25 days). A repeated or
        missing month within a year raises.
    """
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as scratch:
        pieces = []
        for name in sorted(n for n in bundle.namelist() if n.endswith(".nc")):
            bundle.extract(name, scratch)
            with xr.open_dataset(Path(scratch) / name, decode_times=False) as opened:
                time = opened["time"]
                years = years_of(time.to_numpy(), str(time.attrs["units"]), str(time.attrs.get("calendar", "standard")))
                if len(years) % len(MONTHS):
                    raise ValueError(f"{name}: not whole years.")
                months = np.tile(np.arange(len(MONTHS)), len(years) // len(MONTHS))
                field = opened["pr"].load()
                field = field.drop_vars([c for c in field.coords if c not in field.dims])
                millimetres = field * xr.DataArray(_MONTH_DAYS[months] * SECONDS_PER_DAY, dims="time")
                pieces.append(millimetres.assign_coords(time=years * len(MONTHS) + months))
    joined = xr.concat(pieces, dim="time").sortby("time")
    stamps = joined["time"].to_numpy()
    if len(np.unique(stamps)) != len(stamps) or (np.unique(stamps // 12, return_counts=True)[1] != 12).any():
        raise ValueError(f"{archive.name}: some year does not have each month once.")
    joined = joined.rename({"lat": "latitude", "lon": "longitude"})
    joined = joined.assign_coords(longitude=((joined["longitude"] + 180) % 360) - 180)

    return joined.sortby("longitude").sortby("latitude").transpose("time", "latitude", "longitude")
