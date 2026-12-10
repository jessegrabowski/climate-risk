"""
Population-weighted yearly 2 m air temperature of every country, per CMIP6 model and scenario (for the drought tab).

Same reduction as the rain series in ``fiscal/climate_years.py``: the model's yearly field is moved onto the ERA5 lattice
and averaged over each country by the 2020 population. Historical run 1995-2014; scenarios SSP1-2.6, SSP2-4.5 and
SSP5-8.5 for 2015-2100 (the main download and the file with its missing years). Degrees Celsius.

Usage: ``pixi run python experiments/multi/tas_country_years.py``
Output: data/processed/fiscal/tas_yearly.parquet
"""

import logging
import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fiscal"))

import climate_years as cy

from climate_risk.data import cmip6_tas

OUT = cy.OUT / "tas_yearly.parquet"
EXPERIMENTS = [cy.SCENARIOS[k] for k in (1, 2, 5)]
_log = logging.getLogger("tas_country_years")


def reduce(field: xr.DataArray, isos, reducer, people, lon, lat) -> np.ndarray:
    """Country values (years x countries) of a yearly field, a block of years at a time."""
    blocks = [
        reducer.weighted_mean(cy.to_lattice(field.isel(year=slice(s, s + cy.BLOCK)), lon, lat), people)
        for s in range(0, field.sizes["year"], cy.BLOCK)
    ]
    return np.concatenate(blocks, axis=0)


def main() -> None:
    isos, reducer, people, lon, lat = cy.lattice()
    parts = []
    for history in sorted(cmip6_tas.raw_directory(cy.CACHE).glob("*_historical.zip")):
        model = history.stem.removesuffix("_historical")
        _, past = cmip6_tas.read_annual_field(history)
        past = past.sel(year=slice(*cy.BASE))
        values = reduce(past, isos, reducer, people, lon, lat) - 273.15
        parts.append(
            cy.yearly_table(isos, past["year"].to_numpy(), {"tas_c": values}, model=model, experiment="historical")
        )
        for experiment in EXPERIMENTS:
            files = cy.archives(cmip6_tas, "tas", model, experiment)
            if not all(f.exists() for f in files):
                _log.warning("%s %s: files missing", model, experiment)
                continue
            fields = [cmip6_tas.read_annual_field(f)[1] for f in files]
            if any(not np.array_equal(f["latitude"], fields[0]["latitude"]) for f in fields):
                _log.warning("%s %s: grids differ", model, experiment)
                continue
            field = xr.concat(fields, dim="year").sortby("year")
            years = field["year"].to_numpy()
            if len(np.unique(years)) != len(years) or not set(range(2015, cy.END + 1)) <= set(years.tolist()):
                _log.warning("%s %s: years incomplete or repeated", model, experiment)
                continue
            field = field.sel(year=slice(2015, cy.END))
            values = reduce(field, isos, reducer, people, lon, lat) - 273.15
            parts.append(
                cy.yearly_table(isos, field["year"].to_numpy(), {"tas_c": values}, model=model, experiment=experiment)
            )
            _log.info("%s %s", model, experiment)
    pl.concat(parts).write_parquet(OUT)
    print(OUT, flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
