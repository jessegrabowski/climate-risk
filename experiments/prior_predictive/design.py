"""
The real rows, covariates and structure of the main specification's two models, as plain arrays, shared by the prior
predictive checks and the recovery exercise.

    counts   ``build_hazard_model(panel, LINEAR)``: zero-inflated negative binomial, softplus link, country effects, a
             random-walk year effect, ln density, ln GDP per capita (linear), ln population and four hazards.
    size     ``size_tail.size_model(..., by_size=True, skewed=True)``: ln(loss) of the priced country-years, skew-normal,
             spread falling with the predicted size, same effects, the damage covariates.
    chance   ``unpriced.occurrence_model``, version b: logistic chance that a country-year has a priced loss.

All three are the frozen/chosen forms of 1 Dec (counts linear in income; damage candidate i).
"""

import sys

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from spec import DAMAGE, FREQUENCY, build_panel, load_experiment

from climate_risk.models.frequency import MAX_MU, MIN_MU
from climate_risk.models.frequency import TARGET as COUNTS
from climate_risk.models.identification import _prepare, _year_index
from climate_risk.stats.scaling import standardize

tail = load_experiment("main_spec", "size_tail", "size_tail")
unpriced = tail.unpriced
LINEAR = [f for f in FREQUENCY if f != "square_ln_gdp_pc"]
HAZARDS = ["rx5day_popmean", "tc_share_34kt", "tc_rain_log", "q_annual_max_popmean"]
USD_2025_OVER_2015 = 100.0 / 73.6208


@dataclass
class Design:
    """Rows of one model: standardised covariates, country and year of each row, and the names of both."""

    X: np.ndarray
    iso_idx: np.ndarray
    year_idx: np.ndarray
    isos: np.ndarray
    years: np.ndarray
    features: list[str]
    rows: pl.DataFrame


def counts_design(panel: pl.DataFrame | None = None) -> tuple[Design, np.ndarray]:
    """Design of the count model and the recorded counts."""
    panel = unpriced.flags(build_panel()) if panel is None else panel
    prepared = _prepare(panel, LINEAR, [COUNTS])
    iso_idx, isos = pd.factorize(prepared["ISO"], sort=True)
    years, year_idx = _year_index(prepared)
    X = prepared[[f"{f}__standardized" for f in LINEAR]].to_numpy()
    return Design(X, iso_idx, year_idx, np.asarray(isos), years, LINEAR, panel), prepared[COUNTS].to_numpy().astype(int)


def damage_design(panel: pl.DataFrame | None = None) -> tuple[Design, np.ndarray, np.ndarray]:
    """Design of the size and chance models on ALL rows, the recorded losses (thousand US$) and the priced flag."""
    panel = unpriced.flags(build_panel()) if panel is None else panel
    _, scaled = standardize(panel.to_pandas(), DAMAGE)
    iso_idx, isos = pd.factorize(scaled["ISO"], sort=True)
    row_years = scaled["year"].to_numpy().astype(int)
    years = np.arange(row_years.min(), row_years.max() + 1)
    X = scaled[[f"{f}__standardized" for f in DAMAGE]].to_numpy()
    recorded = panel[tail.TARGET].fill_null(0).to_numpy()
    return Design(X, iso_idx, row_years - years.min(), np.asarray(isos), years, DAMAGE, panel), recorded, recorded > 0


def gdp_thousand_usd_2025(panel: pl.DataFrame) -> np.ndarray:
    """Each country-year's GDP in thousand 2025 US$ (World Bank constant 2015 US$ moved to 2025 prices)."""
    return np.exp(panel["ln_gdp_pc"].to_numpy()) * panel["population"].to_numpy() * 1e6 / 1e3 * USD_2025_OVER_2015


def softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def count_mean(eta: np.ndarray) -> np.ndarray:
    """The model's mean of the negative binomial part: softplus, kept inside its clip."""
    return np.clip(softplus(eta), MIN_MU, MAX_MU)
