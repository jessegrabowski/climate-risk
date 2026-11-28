"""
Task 2026-11-28d, part 1: fit hydrometeorological event counts on 1990-2010 and forecast 2011-2023.

The A0 set-up (year-effect model, country effects) with four covariate lists, all on the same rows:
    a_no_climate   ln population density, ln GDP per capita and its square, ln population
    b_rx5day       a + rx5day
    c_rx5day_tc    b + share of people under cyclone winds of 34 knots or more
    d_published    the published list: a + precip_deviation + co2

Held-out years use their observed covariates. Everything that scales a covariate is learnt from 1990-2010 only:
the rx5day z-score within country and the standardisation over rows. Countries with no training row are left out.
The year effect for 2011-2023 is either held at its 2010 value ("held") or continued as the random walk it is
("walk"). The score is the sum over held-out country-years of the log of the posterior mean probability of the
observed count.

Usage: ``pixi run python experiments/hazard_frequency/forecast.py``
"""

import gc

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

from cyclones import TC, panel_with_cyclones
from model import build_hazard_model
from run import BASE, CACHE, COVARIATES, SAMPLE_KWARGS
from scipy.special import logsumexp
from scipy.stats import nbinom

from climate_risk.models.frequency import FEATURES, MAX_MU, MIN_MU, TARGET
from climate_risk.sample import sample_or_load
from climate_risk.stats.scaling import standardize

FITS = CACHE / "idata" / "forecast_test"
RESULTS = Path("results/2026-11-28d-forecast-test")
ROWS = CACHE / "processed" / "forecast_test"
RAIN = "rx5day_popmean"
TRAIN = (1990, 2010)
TEST = (2011, 2023)
CASES = ["LAO", "NPL", "CRI", "BFA", "ZMB", "MAR"]
NO_CLIMATE = [feature for feature in BASE if feature != "precip_deviation"]
SPECS = {
    "a_no_climate": NO_CLIMATE,
    "b_rx5day": [*NO_CLIMATE, RAIN],
    "c_rx5day_tc": [*NO_CLIMATE, RAIN, TC],
    "d_published": list(FEATURES),
}


def rows_for_forecast() -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Training and held-out rows of the A0 panel, with rx5day scaled by the training years of each country."""
    raw = pl.read_parquet(COVARIATES).select("ISO", pl.col("date").dt.year().cast(pl.Int32).alias("year"), RAIN)
    panel = (
        panel_with_cyclones()
        .drop(RAIN)  # the A0 column is scaled over all years, which would use the held-out ones
        .join(raw, on=["ISO", "year"], how="left")
        .with_columns(pl.col("population").log().alias("ln_population"), pl.col(TARGET).fill_null(0))
        .filter(pl.col("year").is_between(TRAIN[0], TEST[1]))
        .drop_nulls([*FEATURES, RAIN, TC])
    )
    train = panel.filter(pl.col("year") <= TRAIN[1])
    scale = train.group_by("ISO").agg(pl.col(RAIN).mean().alias("mean"), pl.col(RAIN).std().alias("sd"))
    panel = panel.join(scale, on="ISO", how="left", maintain_order="left").with_columns(
        pl.when(pl.col("sd") > 0).then((pl.col(RAIN) - pl.col("mean")) / pl.col("sd")).otherwise(0.0).alias(RAIN)
    )
    train = panel.filter(pl.col("year") <= TRAIN[1])
    test = panel.filter(pl.col("year") >= TEST[0])
    seen = test.filter(pl.col("ISO").is_in(train["ISO"].unique().implode()))
    return train, seen.sort("ISO", "date"), test.height - seen.height


def held_out_draws(
    idata, train: pl.DataFrame, test: pl.DataFrame, features: list[str], rng: np.random.Generator
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For each treatment of the year effect: mu (draws x rows), and psi and alpha (draws)."""
    posterior = idata["posterior"].to_dataset().stack(s=("chain", "draw"))
    scaler, _ = standardize(train.to_pandas(), features)
    _, scaled = standardize(test.to_pandas(), features, transformer_fitted=scaler)
    x = scaled[[f"{feature}__standardized" for feature in features]].to_numpy()

    country = posterior["country_effect"].transpose("s", "ISO")
    column = country.indexes["ISO"].get_indexer(test["ISO"].to_numpy())
    assert (column >= 0).all(), "a held-out country has no training effect"
    beta = posterior["beta"].sel(feature=features).transpose("s", "feature").to_numpy()
    base = country.to_numpy()[:, column] + beta @ x.T

    curve = posterior["year_effect"].transpose("s", "year")
    assert int(curve["year"][-1]) == TRAIN[1]
    last = curve.to_numpy()[:, -1]
    horizon = TEST[1] - TRAIN[1]
    sd = posterior["year_effect_sd"].to_numpy()
    walk = last[:, None] + np.cumsum(rng.standard_normal((len(last), horizon)) * sd[:, None], axis=1)
    year_at = test["year"].to_numpy() - TEST[0]
    psi, alpha = posterior["psi"].to_numpy(), posterior["alpha"].to_numpy()

    out = {}
    for label, effect in (("held", np.repeat(last[:, None], len(year_at), axis=1)), ("walk", walk[:, year_at])):
        mu = np.clip(np.logaddexp(0.0, base + effect), MIN_MU, MAX_MU)
        out[label] = (mu, psi, alpha)
    return out


def log_density(observed: np.ndarray, mu: np.ndarray, psi: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Log of the posterior mean probability of each observed count (PyMC's zero-inflated negative binomial)."""
    pointwise = np.empty(len(observed))
    size = alpha[:, None]
    for start in range(0, len(observed), 200):  # a few rows at a time to limit memory
        part = slice(start, start + 200)
        y, rate = observed[part], mu[:, part]
        count = np.log(psi)[:, None] + nbinom.logpmf(y, size, size / (size + rate))
        zero = np.log1p(-psi)[:, None]
        values = np.where(y == 0, np.logaddexp(zero, count), count)
        pointwise[part] = logsumexp(values, axis=0) - np.log(len(psi))
    return pointwise


def simulate(mu: np.ndarray, psi: np.ndarray, alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One predicted count per draw and row."""
    size = alpha[:, None]
    counts = rng.negative_binomial(size, size / (size + mu))
    return counts * (rng.random(mu.shape) < psi[:, None])


def clustered_se(difference: np.ndarray, groups: np.ndarray) -> float:
    """Standard error of a sum of differences when whole countries, not rows, are the independent units."""
    _, index = np.unique(groups, return_inverse=True)
    sums = np.bincount(index, weights=difference)
    return float(np.sqrt(len(sums) * sums.var(ddof=1)))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    ROWS.mkdir(parents=True, exist_ok=True)
    train, test, dropped = rows_for_forecast()
    observed = test[TARGET].to_numpy().astype(int)
    iso = test["ISO"].to_numpy()
    counts = {
        "train_rows": train.height,
        "test_rows": test.height,
        "test_rows_without_training_country": dropped,
        "train_countries": train["ISO"].n_unique(),
        "test_countries": test["ISO"].n_unique(),
        "train_events": int(train[TARGET].sum()),
        "test_events": int(observed.sum()),
    }
    pl.DataFrame([counts]).write_csv(RESULTS / "rows.csv")
    print(counts, flush=True)

    rng = np.random.default_rng(1)
    pointwise: dict[tuple[str, str], np.ndarray] = {}
    scores, case_rows, slopes = [], [], []
    for name, features in SPECS.items():  # one fit in memory at a time
        print(f"== {name}", flush=True)
        model = build_hazard_model(train, features)
        idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
        fitted = idata["observed_data"][TARGET].to_numpy()
        assert np.array_equal(fitted, train[TARGET].to_numpy()), "the saved fit is on other rows"
        diverging = int(np.asarray(idata["sample_stats"]["diverging"].values).sum())
        diagnostics = az.summary(
            idata, var_names=["beta", "country_effect", "year_effect_sd", "psi", "alpha"], kind="diagnostics"
        )
        rhat = float(diagnostics["r_hat"].max())
        for feature in features:
            draws = idata["posterior"]["beta"].sel(feature=feature).to_numpy().ravel()
            low, high = np.quantile(draws, [0.055, 0.945])
            slopes.append({"spec": name, "feature": feature, "mean": float(draws.mean()), "lb": low, "ub": high})
        for treatment, (mu, psi, alpha) in held_out_draws(idata, train, test, features, rng).items():
            density = log_density(observed, mu, psi, alpha)
            pointwise[name, treatment] = density
            expected = psi[:, None] * mu
            mean = expected.mean(axis=0)
            predicted = simulate(mu, psi, alpha, rng)
            scores.append(
                {
                    "spec": name,
                    "year_effect": treatment,
                    "log_density": float(density.sum()),
                    "mean_absolute_error": float(np.abs(mean - observed).mean()),
                    "predicted_events": float(mean.sum()),
                    "observed_events": int(observed.sum()),
                    "divergences": diverging,
                    "max_r_hat": rhat,
                }
            )
            for country in CASES:
                mine = iso == country
                if not mine.any():
                    continue
                totals = predicted[:, mine].sum(axis=1)
                low, high = np.quantile(totals, [0.055, 0.945])
                case_rows.append(
                    {
                        "spec": name,
                        "year_effect": treatment,
                        "ISO": country,
                        "years": int(mine.sum()),
                        "observed": int(observed[mine].sum()),
                        "predicted": float(mean[mine].sum()),
                        "lb": float(low),
                        "ub": float(high),
                    }
                )
        del idata, model, mu, expected, predicted
        gc.collect()

    for row in scores:
        key = (row["spec"], row["year_effect"])
        difference = pointwise[key] - pointwise["a_no_climate", row["year_effect"]]
        row["difference_to_a"] = float(difference.sum())
        row["se_rows"] = float(np.sqrt(len(difference) * difference.var(ddof=1)))
        row["se_countries"] = clustered_se(difference, iso)
    pl.DataFrame(scores).write_csv(RESULTS / "scores.csv")
    pl.DataFrame(case_rows).write_csv(RESULTS / "case_countries.csv")
    pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")
    pl.DataFrame(
        {"ISO": iso, "year": test["year"], "observed": observed}
        | {f"{name}_{treatment}": values for (name, treatment), values in pointwise.items()}
    ).write_csv(ROWS / "pointwise_log_density.csv")  # country-year EM-DAT counts stay out of git
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(12)
    print(pl.DataFrame(scores), pl.DataFrame(case_rows), sep="\n", flush=True)


if __name__ == "__main__":
    main()
