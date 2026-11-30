"""
Damage model: disasters recorded without a loss figure (queue Q5).

A damage model here is (chance that a country-year has a loss) x (size of the loss). The size part is the main
specification's log-normal, which only ever learns from priced country-years, so it is shared by all versions. The
versions differ in the chance:

    a  published zero-filling   one constant chance of a PRICED loss; unpriced disaster years count as "no loss"
    b  priced, modelled         logistic: chance of a priced loss from the main covariates; unpriced years count as no
    c  unpriced missing         as b, but unpriced disaster years are left out
    d  unpriced are losses      (extra, not asked) chance of any recorded disaster; unpriced years take the priced size

Scored on left-out data two ways: PSIS-LOO over country-years, and fitting 1990-2010 to predict 2011-2023.
Expected annual loss is the average over each case country's 2014-2023 rows of chance x mean size (thousand US$).

Usage: ``pixi run python experiments/main_spec/unpriced.py`` (after ``fits.py``)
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
import xarray as xr

from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from run import SAMPLE_KWARGS, interval
from spec import DAMAGE, IDATA, build_panel, load_experiment

from climate_risk.models.blocks import add_hierarchical_effect
from climate_risk.models.damage import MIN_MU, TARGET
from climate_risk.models.frequency import TARGET as COUNTS
from climate_risk.sample import sample_or_load
from climate_risk.stats.scaling import standardize

damage = load_experiment("damage_hazard", "fit", "damage_fit")
split_of = load_experiment("main_spec", "forecast", "main_forecast")

RESULTS = Path("results/2026-11-30-unpriced-damage")
CASES = ["LAO", "NPL", "CRI", "BFA", "ZMB", "MAR"]
RECENT = (2014, 2023)
VERSIONS = ("b", "c", "d")


def flags(panel: pl.DataFrame) -> pl.DataFrame:
    """Mark priced country-years, and disaster years that nobody priced."""
    priced = pl.col(TARGET).fill_null(0) > 0
    disaster = pl.col(COUNTS).fill_null(0) > 0
    return panel.with_columns(priced.alias("priced"), (disaster & ~priced).alias("unpriced"))


def occurrence_data(panel: pl.DataFrame, version: str) -> tuple[pl.DataFrame, np.ndarray]:
    """The rows one occurrence model learns from, and its yes/no outcome."""
    if version == "c":
        rows = panel.filter(~pl.col("unpriced"))
        return rows, rows["priced"].to_numpy().astype(int)
    outcome = pl.col("priced") | pl.col("unpriced") if version == "d" else pl.col("priced")
    return panel, panel.select(outcome).to_series().to_numpy().astype(int)


def occurrence_model(rows: pl.DataFrame, outcome: np.ndarray, scaling_rows: pl.DataFrame) -> pm.Model:
    """Logistic model with the damage model's covariates, country effects and a random-walk year effect."""
    scaler, _ = standardize(scaling_rows.to_pandas(), DAMAGE)
    _, scaled = standardize(rows.to_pandas(), DAMAGE, transformer_fitted=scaler)
    iso_idx, isos = pd.factorize(scaled["ISO"], sort=True)
    row_years = scaled["year"].to_numpy().astype(int)
    years = np.arange(row_years.min(), row_years.max() + 1)
    coords = {"feature": DAMAGE, "obs_id": np.arange(len(scaled)), "ISO": isos, "year": years}
    with pm.Model(coords=coords) as model:
        X = pm.Data("X", scaled[[f"{f}__standardized" for f in DAMAGE]].to_numpy(), dims=["obs_id", "feature"])
        country_effect, _, _, _ = add_hierarchical_effect(name="country", group_dim="ISO", use_zerosum_offset=True)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, dims="feature")
        sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
        step = pm.Normal("year_effect_step", mu=0.0, sigma=1.0, shape=len(years) - 1)
        walk = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
        logit = country_effect[iso_idx] + X @ beta + walk[row_years - years.min()]
        pm.Bernoulli("occurred", logit_p=logit, observed=outcome, dims="obs_id")
    return model


def linear(idata, rows: pl.DataFrame, scaling_rows: pl.DataFrame) -> np.ndarray:
    """Posterior draws x rows of country effect + covariates + year effect (held at the last fitted year after it)."""
    posterior = idata["posterior"].to_dataset().stack(s=("chain", "draw"))
    scaler, _ = standardize(scaling_rows.to_pandas(), DAMAGE)
    _, scaled = standardize(rows.to_pandas(), DAMAGE, transformer_fitted=scaler)
    x = scaled[[f"{f}__standardized" for f in DAMAGE]].to_numpy()
    country = posterior["country_effect"].transpose("s", "ISO")
    column = country.indexes["ISO"].get_indexer(rows["ISO"].to_numpy())
    assert (column >= 0).all()
    beta = posterior["beta"].sel(feature=DAMAGE).transpose("s", "feature").to_numpy()
    curve = posterior["year_effect"].transpose("s", "year")
    fitted_years = curve["year"].to_numpy()
    year = np.clip(rows["year"].to_numpy(), fitted_years[0], fitted_years[-1]) - fitted_years[0]
    return country.to_numpy()[:, column] + beta @ x.T + curve.to_numpy()[:, year]


def draws_of(idata, name: str) -> np.ndarray:
    return idata["posterior"][name].stack(s=("chain", "draw")).to_numpy()


def mean_log(values: np.ndarray) -> np.ndarray:
    """Log of the posterior mean of a probability given its log per draw (draws x rows)."""
    return logsumexp(values, axis=0) - np.log(len(values))


def fit_versions(panel: pl.DataFrame, scaling: pl.DataFrame, prefix: str, report: list | None) -> dict:
    """Fit (or load) the occurrence models b, c and d on ``panel``."""
    fits = {}
    for version in VERSIONS:
        rows, outcome = occurrence_data(panel, version)
        model = occurrence_model(rows, outcome, scaling)
        print(f"== {prefix} occurrence {version}: {rows.height} rows, {outcome.sum()} yes", flush=True)
        idata = sample_or_load(
            str(IDATA / f"{prefix}_occurrence_{version}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS
        )
        assert np.array_equal(idata["observed_data"]["occurred"].to_numpy(), outcome)
        if report is not None:
            diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
            loo = az.loo(idata, var_name="occurred", pointwise=True)
            report.append(
                {
                    "version": version,
                    "rows": rows.height,
                    "yes": int(outcome.sum()),
                    "elpd": float(loo.elpd),
                    "pareto_k_gt_0.7": int((loo.pareto_k > 0.7).sum()),
                    "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                    "max_r_hat": float(diagnostics["r_hat"].max()),
                }
            )
            fits[f"elpd_{version}"] = np.asarray(loo.elpd_i)
        fits[version] = idata
        del model
        gc.collect()
    return fits


def constant_chance(yes: int, rows: int, draws: int) -> np.ndarray:
    """Version a: the published model's ``psi``, whose posterior under a flat prior is exactly this Beta."""
    return np.random.default_rng(1).beta(1 + yes, 1 + rows - yes, draws)


def compare(name: str, first: np.ndarray, second: np.ndarray) -> dict:
    difference = first - second
    return {
        "test": name,
        "elpd_difference": float(difference.sum()),
        "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = flags(build_panel())
    counts = {
        "rows": panel.height,
        "priced": int(panel["priced"].sum()),
        "unpriced_disaster_years": int(panel["unpriced"].sum()),
        "no_disaster_no_loss": int((~panel["priced"] & ~panel["unpriced"]).sum()),
    }
    pl.DataFrame([counts]).write_csv(RESULTS / "rows.csv")
    print(counts, flush=True)

    report: list[dict] = []
    fits = fit_versions(panel, panel, "all", report)
    pl.DataFrame(report).write_csv(RESULTS / "occurrence_models.csv")

    # Size part: the main damage fit. Chance part: constant (a) or one of the logistic fits.
    recent = panel.filter(pl.col("ISO").is_in(CASES), pl.col("year").is_between(*RECENT)).sort("ISO", "year")
    with xr.open_datatree(IDATA / "damage_main.nc") as size:
        mu = np.maximum(np.logaddexp(0.0, linear(size, recent, panel)), MIN_MU)
        sigma = draws_of(size, "sigma")
    mean_size = np.exp(mu + sigma[:, None] ** 2 / 2)
    median_size = np.exp(mu)
    chance = {"a": np.repeat(constant_chance(counts["priced"], panel.height, len(sigma))[:, None], recent.height, 1)}
    for version in VERSIONS:
        chance[version] = expit(linear(fits[version], recent, panel))
    losses = []
    for version, p in chance.items():
        for country in CASES:
            mine = recent["ISO"].to_numpy() == country
            if not mine.any():
                continue
            values = (p[:, mine] * mean_size[:, mine]).mean(axis=1) / 1000  # million US$ a year
            middle = (p[:, mine] * median_size[:, mine]).mean(axis=1) / 1000
            low, high = interval(values)
            observed = recent.filter(pl.col("ISO") == country)
            losses.append(
                {
                    "version": version,
                    "ISO": country,
                    "years": int(mine.sum()),
                    "chance": float(p[:, mine].mean()),
                    "expected_musd_median": float(np.median(values)),
                    "lb": low,
                    "ub": high,
                    "with_median_size_musd": float(np.median(middle)),
                    "observed_priced_mean_musd": float(observed[TARGET].fill_null(0).mean()) / 1000,
                    "priced_years": int(observed["priced"].sum()),
                    "unpriced_years": int(observed["unpriced"].sum()),
                }
            )
    pl.DataFrame(losses).write_csv(RESULTS / "expected_loss.csv")

    priced = panel["priced"].to_numpy().astype(float)
    k, n = priced.sum(), len(priced)
    p_left = (1 + k - priced) / (2 + n - 1)  # version a with the row left out
    elpd_a = np.log(np.where(priced == 1, p_left, 1 - p_left))
    comparisons = [compare("LOO priced yes/no: b minus a", fits["elpd_b"], elpd_a)]
    del fits, mu, mean_size, median_size, chance
    gc.collect()

    # Left-out years: fit 1990-2010, predict 2011-2023, with rain and flow scaled by the training years only.
    train, test, _ = split_of.split()
    train, test = flags(train), flags(test)
    later = fit_versions(train, train, "forecast", None)
    model = damage.build_model(train, DAMAGE, year_effect=True)
    print("== forecast size", flush=True)
    size = sample_or_load(str(IDATA / "forecast_damage_size.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
    assert np.allclose(size["observed_data"][TARGET].to_numpy(), train[TARGET].fill_null(0).to_numpy())

    happened = test["priced"].to_numpy()
    sigma = draws_of(size, "sigma")[:, None]
    mu = np.maximum(np.logaddexp(0.0, linear(size, test, train)), MIN_MU)
    log_y = np.log(np.where(happened, test[TARGET].fill_null(0).to_numpy(), 1.0))
    size_density = mean_log(-0.5 * ((log_y - mu) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi))
    p = {"a": np.full(test.height, (1 + train["priced"].sum()) / (2 + train.height))}
    for version in VERSIONS:
        p[version] = expit(linear(later[version], test, train)).mean(axis=0)
    scores, pointwise = [], {}
    for version, chance_test in p.items():
        pointwise[version] = np.log(np.where(happened, chance_test, 1 - chance_test))
        scores.append(
            {
                "version": version,
                "test_rows": test.height,
                "priced_in_test": int(happened.sum()),
                "predicted_loss_years": float(chance_test.sum()),
                "log_score_priced_yes_no": float(pointwise[version].sum()),
                "log_density_of_priced_sizes_shared": float(size_density[happened].sum()),
            }
        )
    pl.DataFrame(scores).write_csv(RESULTS / "forecast_scores.csv")
    comparisons += [compare(f"2011-2023 priced yes/no: {v} minus a", pointwise[v], pointwise["a"]) for v in VERSIONS]
    pl.DataFrame(comparisons).write_csv(RESULTS / "comparisons.csv")
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(14)
    for table in (report, losses, scores, comparisons):
        print(pl.DataFrame(table), flush=True)


if __name__ == "__main__":
    main()
