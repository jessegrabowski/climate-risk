"""
The damage model with local hazard covariates instead of CO2 and the precipitation deviation (task 2026-11-27, part 2).

The set-up is copied from ``climate_risk.models.damage.build_damage_model`` (not edited): hurdle log-normal on
``Total_Damage_Adjusted_hydro`` (thousand US$), zero-sum hierarchical country intercept, Normal(0, 1) slopes, softplus
link, and null damage filled with 0 as the library does.

    D0   as published (ln population density, ln GDP per capita, precipitation deviation, co2, ln population)
    D1   without co2 and the precipitation deviation, plus the random-walk year effect of the frequency work
    D2   D1 + rx5day (population-weighted, z-scored within country) + share of population under 34-knot cyclone winds

All three use the same country-years. Usage: ``pixi run python experiments/damage_hazard/fit.py``
"""

import gc
import sys

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from model import within_country_z

from climate_risk.models.blocks import add_data, add_hierarchical_effect
from climate_risk.models.damage import FEATURES, MIN_MU, TARGET, build_damage_model
from climate_risk.replication_data import create_replication_data
from climate_risk.sample import sample_or_load
from climate_risk.stats.scaling import standardize

CACHE = Path("data")
FITS = CACHE / "idata" / "damage_hazard"
RESULTS = Path("results/2026-11-27-damage-hazard")
COVARIATES = CACHE / "processed" / "covariates"
SAMPLE_KWARGS = {"chains": 4, "draws": 2000, "tune": 1000, "random_seed": 1, "target_accept": 0.95}

BASE = ["ln_population_density", "ln_gdp_pc", "ln_population"]
HAZARDS = ["rx5day_popmean", "tc_share_34kt"]
SPECS = {
    "D0": dict(features=list(FEATURES), year_effect=False),
    "D1": dict(features=BASE, year_effect=True),
    "D2": dict(features=[*BASE, *HAZARDS], year_effect=True),
}


def build_panel() -> pl.DataFrame:
    """The published damage rows that also have both hazard covariates."""
    published = create_replication_data(CACHE).with_columns(pl.col("population").log().alias("ln_population"))
    published = published.drop_nulls(FEATURES).with_columns(pl.col("date").dt.year().cast(pl.Int64).alias("year"))
    rain = pl.read_parquet(COVARIATES / "global_country_year.parquet").select(
        "ISO", pl.col("year").cast(pl.Int64), "rx5day_popmean"
    )
    storms = pl.read_parquet(COVARIATES / "tc_country_year.parquet").select(
        "ISO", pl.col("year").cast(pl.Int64), "tc_share_34kt"
    )
    joined = published.join(rain, on=["ISO", "year"], how="left").join(storms, on=["ISO", "year"], how="left")
    assert joined.height == published.height, "a join duplicated rows"
    joined = within_country_z(joined.sort("ISO", "date"), ["rx5day_popmean"])
    complete = joined.drop_nulls(HAZARDS)
    print(f"published rows {published.height}, with both hazards {complete.height}", flush=True)
    return complete


def prepare(panel: pl.DataFrame, features: list[str]) -> pd.DataFrame:
    """As the library's ``_prepare_panel`` for any list of covariates."""
    complete = panel.drop_nulls(features).with_columns(pl.col(TARGET).fill_null(0)).to_pandas()
    _, standardized = standardize(complete, features)
    return standardized


def build_model(panel: pl.DataFrame, features: list[str], *, year_effect: bool) -> pm.Model:
    """The library damage model with chosen covariates and, optionally, a shared random-walk year effect."""
    standardized = prepare(panel, features)
    iso_idx, isos = pd.factorize(standardized["ISO"], sort=True)
    row_years = pd.to_datetime(standardized["date"]).dt.year.to_numpy()
    years = np.arange(row_years.min(), row_years.max() + 1)
    coords = {"feature": features, "obs_id": np.arange(len(standardized)), "ISO": isos, "year": years}

    with pm.Model(coords=coords) as model:
        X, y = add_data(
            [f"{f}__standardized" for f in features], standardized, target=TARGET, dims=["obs_id", "feature"]
        )
        iso_idx_data = pm.Data("iso_idx", iso_idx, dims="obs_id")
        country_effect, _, _, _ = add_hierarchical_effect(name="country", group_dim="ISO", use_zerosum_offset=True)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, dims="feature")
        latent = country_effect[iso_idx_data] + X @ beta
        if year_effect:
            sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
            step = pm.Normal("year_effect_step", mu=0.0, sigma=1.0, shape=len(years) - 1)
            walk = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
            latent = latent + walk[row_years - years.min()]
        mu = pt.clip(pt.softplus(latent), MIN_MU, np.inf)
        psi = pm.Beta("psi", alpha=1.0, beta=1.0)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        pm.HurdleLogNormal(TARGET, psi=psi, mu=mu, sigma=sigma, observed=y, dims="obs_id")

    return model


def check_matches_library(panel: pl.DataFrame) -> None:
    """D0 must be the library model: the same log-probability at the same point."""
    reference = build_damage_model(panel)
    mine = build_model(panel, **SPECS["D0"])
    point = reference.initial_point()
    a, b = reference.compile_logp()(point), mine.compile_logp()(point)
    assert np.isclose(a, b), f"builder differs from the library: {a} vs {b}"
    print(f"builder check: logp {a:.3f} == {b:.3f}", flush=True)


def interval(draws: np.ndarray, mass: float = 0.89) -> tuple[float, float]:
    """Narrowest interval holding ``mass`` of the draws."""
    ordered = np.sort(draws)
    width = int(np.ceil(mass * len(ordered)))
    spans = ordered[width - 1 :] - ordered[: len(ordered) - width + 1]
    start = int(np.argmin(spans))
    return float(ordered[start]), float(ordered[start + width - 1])


def row_counts(panel: pl.DataFrame) -> None:
    """How the damage figure looks in the rows used: priced, no event, or an event nobody priced."""
    events = pl.col("hydrological_disasters").fill_null(0) > 0
    counts = {
        "country_years_used": panel.height,
        "countries": panel["ISO"].n_unique(),
        "first_year": panel["year"].min(),
        "last_year": panel["year"].max(),
        "priced_positive": panel.filter(pl.col(TARGET) > 0).height,
        "recorded_zero": panel.filter(pl.col(TARGET) == 0).height,
        "no_event_null_filled_0": panel.filter(pl.col(TARGET).is_null() & ~events).height,
        "event_unpriced_null_filled_0": panel.filter(pl.col(TARGET).is_null() & events).height,
    }
    pl.DataFrame([counts]).write_csv(RESULTS / "rows.csv")
    print(counts, flush=True)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    row_counts(panel)
    check_matches_library(panel)

    slopes, models, loos = [], [], {}
    for name, spec in SPECS.items():  # one fit in memory at a time
        model = build_model(panel, **spec)
        print(f"== {name}", flush=True)
        idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
        loos[name] = az.loo(idata, var_name=TARGET, pointwise=True)
        diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
        models.append(
            {
                "model": name,
                "rows": panel.height,
                "elpd": float(loos[name].elpd),
                "pareto_k_gt_0.7": int((loos[name].pareto_k > 0.7).sum()),
                "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                "max_r_hat": float(diagnostics["r_hat"].max()),
                "min_ess_bulk": float(diagnostics["ess_bulk"].min()),
            }
        )
        posterior = idata["posterior"]
        for term in [*spec["features"], "sigma", "psi", *(["year_effect_sd"] if spec["year_effect"] else [])]:
            if term in spec["features"]:
                draws, sd = posterior["beta"].sel(feature=term).to_numpy().ravel(), float(panel[term].std())
            else:
                draws, sd = posterior[term].to_numpy().ravel(), None
            low, high = interval(draws)
            slopes.append(
                {
                    "model": name,
                    "term": term,
                    "mean": float(draws.mean()),
                    "hdi89_lb": low,
                    "hdi89_ub": high,
                    "sd_of_covariate": sd,
                }
            )
        del idata, model, posterior
        gc.collect()
        pl.DataFrame(models).write_csv(RESULTS / "models.csv")
        pl.DataFrame(slopes, infer_schema_length=None).write_csv(RESULTS / "slopes.csv")

    comparisons = []
    for first, second in (("D2", "D1"), ("D1", "D0"), ("D2", "D0")):
        difference = np.asarray(loos[first].elpd_i) - np.asarray(loos[second].elpd_i)
        comparisons.append(
            {
                "model": first,
                "against": second,
                "elpd_difference": float(difference.sum()),
                "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
            }
        )
    pl.DataFrame(comparisons).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(40)
    print(pl.DataFrame(slopes, infer_schema_length=None), pl.DataFrame(models), pl.DataFrame(comparisons), flush=True)


if __name__ == "__main__":
    main()
