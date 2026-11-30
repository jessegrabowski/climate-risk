"""
THE main specification (queue Q4, 30 Nov): the one list of covariates and rows that Q4 to Q6 refer to.

Counts: hydrological disasters (storm, flood, wet mass movement), zero-inflated negative binomial, country effects, a
shared random-walk year effect (reporting). Damage: hurdle log-normal with the same set-up. Drought is not in these
counts; it has its own occurrence model (``experiments/drought/model.py``).

    rx5day_popmean         ERA5 wettest 5 days, population-weighted, z-scored within country
    tc_share_34kt          share of population under cyclone winds of 34 knots or more
    tc_rain_log            log(1 + mm / 100) of ERA5 rain along storm tracks, summed over the year's storms; 0 if none
    q_annual_max_popmean   GloFAS largest daily river flow, population-weighted, z-scored within country

The published precipitation deviation and co2 are not in it. The storm-rain form was fixed before any fit with it.
"""

import importlib.util
import sys

from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from river import panel_with_rivers
from run import BASE, COVARIATES

from climate_risk.models.damage import FEATURES as PUBLISHED_DAMAGE

EXPERIMENTS = Path(__file__).resolve().parent.parent
RAIN = "rx5day_popmean"
TC = "tc_share_34kt"
TC_RAIN = "tc_rain_log"
FLOW = "q_annual_max_popmean"
ANOMALY = "precip_anom_std_popmean"
HAZARDS = [RAIN, TC, TC_RAIN, FLOW]
WITHIN_COUNTRY = [RAIN, FLOW]
FREQUENCY_CONTROLS = [feature for feature in BASE if feature != "precip_deviation"]
DAMAGE_CONTROLS = [feature for feature in PUBLISHED_DAMAGE if feature not in ("precip_deviation", "co2")]
FREQUENCY = [*FREQUENCY_CONTROLS, *HAZARDS]
DAMAGE = [*DAMAGE_CONTROLS, *HAZARDS]
STORM_CASES = COVARIATES.parent / "storm_v2" / "cases_measures.parquet"
IDATA = Path("data/idata/main_spec")
RESULTS = Path("results/2026-11-30-main-spec")


def storm_rain() -> pl.DataFrame:
    """ISO, year and ``tc_rain_log`` for every country-year with a physical storm."""
    return (
        pl.read_parquet(STORM_CASES)
        .group_by("ISO", pl.col("year").cast(pl.Int32))
        .agg((pl.col("rain_mm").fill_null(0).sum() / 100).log1p().alias(TC_RAIN))
    )


def add_storm_rain(panel: pl.DataFrame) -> pl.DataFrame:
    joined = panel.join(storm_rain(), on=["ISO", "year"], how="left", maintain_order="left")
    assert joined.height == panel.height
    return joined.with_columns(pl.col(TC_RAIN).fill_null(0.0))


def build_panel() -> pl.DataFrame:
    """The main-specification rows (the Q3 rows), with every covariate of the frequency and damage models."""
    panel, _ = panel_with_rivers()
    return add_storm_rain(panel).with_columns(pl.col("population").log().alias("ln_population"))


def raw_hazards() -> pl.DataFrame:
    """ISO, year and the unscaled values of the within-country covariates (for the forecast test and scenarios)."""
    return pl.read_parquet(COVARIATES).select(
        "ISO", pl.col("date").dt.year().cast(pl.Int32).alias("year"), *WITHIN_COUNTRY
    )


def load_experiment(folder: str, module: str, name: str):
    """Import ``experiments/<folder>/<module>.py`` under ``name`` (several folders have a ``fit.py``)."""
    found = importlib.util.spec_from_file_location(name, EXPERIMENTS / folder / f"{module}.py")
    loaded = importlib.util.module_from_spec(found)
    found.loader.exec_module(loaded)
    return loaded
