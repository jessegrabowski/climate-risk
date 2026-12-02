"""
Laos's climate-economy fit and forecast, built the way the repository's September fits for India, Morocco, Nepal and
China were (see ``climate_risk/models/climate_economy_fit.py``): the old model's forecast of population, income, CO2 and
rain, from which its future damage curves are drawn. Needed because no Laos fit was saved.

Saved to ``data/idata/climate_economy_lao.nc`` and ``climate_economy_lao_forecast.nc`` (the same names the others use).
Usage: ``pixi run python experiments/comparison/climate_economy_lao.py``
"""

import dataclasses
import sys

from pathlib import Path

import pandas as pd

from climate_risk.data.pwt import load_pwt_data
from climate_risk.models.climate_economy_fit import (
    build_model,
    build_observed_series,
    build_priors,
    fit,
    forecast,
    growth_accounting,
)

CACHE = Path("data")
ISO = "LAO"
OVERRIDE = None if "--override" not in sys.argv else float(sys.argv[sys.argv.index("--override") + 1])


def main() -> None:
    pwt = load_pwt_data(CACHE).to_pandas()
    series = build_observed_series(iso=ISO, frontier="USA", cache_dir=CACHE, start="1990")
    # The panel now carries a 2026 row with no data, which makes the observed table one row longer than the CO2 path
    # the warming equation is fitted against; rows after the last observed year are dropped.
    series = dataclasses.replace(series, observed=series.observed.loc[: series.last])
    print("observed", series.first.year, series.last.year, series.pwt_last.year, len(series.observed), flush=True)
    accounting = growth_accounting(
        iso=ISO, frontier="USA", series=series, pwt=pwt, cache_dir=CACHE, labour_share_override=OVERRIDE
    )
    model, climate_economy = build_model(
        iso=ISO, frontier="USA", series=series, accounting=accounting, priors=build_priors()
    )
    idata = fit(model=model, idata_path=CACHE / "idata" / "climate_economy_lao.nc")
    years = 2100 - series.last.year
    ahead = forecast(climate_economy=climate_economy, idata=idata, start=pd.Timestamp(series.last), periods=years)
    path = CACHE / "idata" / "climate_economy_lao_forecast.nc"
    ahead.to_netcdf(path)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
