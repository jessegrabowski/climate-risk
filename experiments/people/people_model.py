"""
Models of people series (task 7 Dec, step 2): the dollar-damage hurdle (chance of a recorded value x size of it) with a different target.

    affected   ln(total affected per million inhabitants), skew-normal with spread falling with size, softplus location (as the dollar size model)
    deaths     ln(deaths), normal with spread falling with size, softplus location (ln deaths is right-skewed 0.4, so no left-skew term)

The chance part is the dollar model's occurrence model (version b: a country-year counts as "yes" when the series is positive; blanks are no).
Same covariates (``DAMAGE``), country effects (zero-sum), random-walk year effect and priors as the dollar size model, except the
constants that depend on the units of the target: the centre and range of the location where the spread is read, the location prior, and the
starting values (a dollar fit starts near ln(loss) of 12; these series sit near 7 and 3). Fits go to ``data/idata/people/``.
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "main_spec"))

import size_tail as tail

from spec import DAMAGE

from climate_risk.models.blocks import add_hierarchical_effect
from climate_risk.models.damage import MIN_MU
from climate_risk.stats.scaling import standardize

FITS = Path("data/idata/people")
PANEL = Path("results/2026-12-07-people/people_panel.parquet")
CONFIG = {
    "affected": {
        "centre": 7.0,
        "span": (1.5, 13.0),
        "loc_prior": (7.0, 3.0),
        "skewed": True,
        "start": {"country_effect_loc": 7.5, "sigma": 3.0, "skew": -2.0, "spread_slope": -0.09},
    },
    "deaths": {
        "centre": 3.2,
        "span": (0.3, 7.0),
        "loc_prior": (3.0, 2.0),
        "skewed": False,
        "start": {"country_effect_loc": 3.2, "sigma": 1.9, "spread_slope": -0.05},
    },
}


def load_panel() -> pl.DataFrame:
    """The main-spec rows with the people series, plus ``affected_per_million`` (the size target) and the yes/no flags."""
    p = pl.read_parquet(PANEL)
    return p.with_columns(
        (pl.col("affected_hydro") / pl.col("population")).alias("affected_per_million"),
    ).with_columns(
        (pl.col("affected_per_million").fill_null(0) > 0).alias("affected_yes"),
        (pl.col("deaths_hydro").fill_null(0) > 0).alias("deaths_yes"),
    )


TARGET = {"affected": "affected_per_million", "deaths": "deaths_hydro"}


def size_model(panel: pl.DataFrame, series: str) -> pm.Model:
    cfg = CONFIG[series]
    _, scaled = standardize(panel.to_pandas(), DAMAGE)
    iso_idx, isos = pd.factorize(scaled["ISO"], sort=True)
    row_years = scaled["year"].to_numpy().astype(int)
    years = np.arange(row_years.min(), row_years.max() + 1)
    yes = scaled[f"{series}_yes"].to_numpy().astype(bool)
    X = scaled.loc[yes, [f"{f}__standardized" for f in DAMAGE]].to_numpy()
    observed = np.log(scaled.loc[yes, TARGET[series]].to_numpy())
    coords = {"feature": DAMAGE, "obs_id": np.arange(yes.sum()), "ISO": isos, "year": years}
    with pm.Model(coords=coords) as model:
        data = pm.Data("X", X, dims=["obs_id", "feature"])
        country_effect, _, _, _ = add_hierarchical_effect(
            name="country",
            loc_mu=cfg["loc_prior"][0],
            loc_sigma=cfg["loc_prior"][1],
            group_dim="ISO",
            use_zerosum_offset=True,
        )
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, dims="feature")
        sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
        step = pm.Normal("year_effect_step", mu=0.0, sigma=1.0, shape=len(years) - 1)
        walk = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
        latent = country_effect[iso_idx[yes]] + data @ beta + walk[row_years[yes] - years.min()]
        mu = pt.clip(pt.softplus(latent), MIN_MU, np.inf)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        slope = pm.Normal("spread_slope", mu=0.0, sigma=0.2)
        spread = sigma * pt.exp(slope * (pt.clip(mu, *cfg["span"]) - cfg["centre"]))
        if cfg["skewed"]:
            alpha = pm.TruncatedNormal("skew", mu=0.0, sigma=3.0, upper=tail.SKEW_BELOW)
            pm.CustomDist(
                "ln_value",
                mu,
                spread,
                alpha,
                logp=tail.skew_normal_logp,
                random=tail.skew_normal_random,
                observed=observed,
                dims="obs_id",
            )
        else:
            pm.Normal("ln_value", mu=mu, sigma=spread, observed=observed, dims="obs_id")
    return model


def size_kwargs(model: pm.Model, series: str) -> dict:
    start = CONFIG[series]["start"]
    return {
        **tail.SAMPLE_KWARGS,
        **tail.CAREFUL,
        "tune": tail.SKEWED_TUNE,
        "initvals": start,
        "compile_kwargs": {"jitter_rvs": {v for v in model.free_RVs if v.name not in start}},
    }


def chance_model(panel: pl.DataFrame, series: str) -> pm.Model:
    outcome = panel[f"{series}_yes"].to_numpy().astype(int)
    return tail.unpriced.occurrence_model(panel, outcome, panel)
