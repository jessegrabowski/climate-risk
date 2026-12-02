"""
Yearly loss curves of the OLD model: the published specification as the repository ported it.

Counts (zero-inflated negative binomial; CO2, precipitation deviation, income and its square, population) times the
size of a country-year's total loss (hurdle log-normal; the same covariates without the square). Neither has a year
effect or a hazard measure beyond rainfall deviation. Fitted September 2026 (``frequency_stage2.nc``,
``damage_stage2.nc``). Future covariates come from the climate-economy forecast of each country
(``climate_economy_<iso>_forecast.nc``): population, income, CO2 and rain extended along their own trends, with no
pathway to choose. A year's yearly loss is, as in ``climate_risk/models/damage_curves.py``, a drawn count times a drawn
loss.

Exact: per posterior draw the yearly loss is a mixture over the count, so each level is solved by bisection (no
simulation). Reported as in the new curves: median and 89% range over draws, plus the pooled predictive level.
Money: thousand 2025 US$ as in the EM-DAT file, shown in US$.

Usage: ``pixi run python experiments/comparison/old_curves.py <ISO3> ...``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import ndtr
from scipy.stats import nbinom

from climate_risk.models import damage, frequency
from climate_risk.models.damage import TARGET as DAMAGE_TARGET
from climate_risk.models.damage_curves import _future_mu
from climate_risk.models.future_covariates import project_future_covariates
from climate_risk.replication_data import create_replication_data

CACHE = Path("data")
IDATA = CACHE / "idata"
RESULTS = Path("results/2026-12-02-model-comparison")
YEARS = (2030, 2035, 2040, 2050)
TODAY = 2023
PERIODS = (10, 50, 100, 200)
THIN, MAX_COUNT = 4, 600  # 1,000 of the 4,000 draws; counts up to 600 (the model clips its mean at 300)


def exceedance(par: dict[str, np.ndarray], ln_loss: np.ndarray) -> np.ndarray:
    """Per draw, the chance that the year's loss exceeds exp(``ln_loss``) thousand US$ (a count times one loss)."""
    count = np.arange(1, MAX_COUNT + 1)
    z = (ln_loss[:, None] - np.log(count)[None, :] - par["loc"][:, None]) / par["sigma"][:, None]
    return (par["pmf"] * par["psi_size"][:, None] * (1.0 - ndtr(z))).sum(axis=1)


def solve(chance_above, draws: int, target: float, any_loss: np.ndarray) -> np.ndarray:
    low, high = np.full(draws, -15.0), np.full(draws, 60.0)
    for _ in range(60):
        middle = (low + high) / 2
        above = chance_above(middle) > target
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    return np.where(any_loss > target, np.exp((low + high) / 2), 0.0)


def parameters(iso: str, covariates: pl.DataFrame, panel: pl.DataFrame, fq: xr.DataTree, dm: xr.DataTree) -> list[dict]:
    """One dict per year of draw-wise parameters of the count and of the size of a loss."""
    frame = dict(future_covariates=covariates, historical_panel=panel, iso=iso)
    mu_count = _future_mu(**frame, features=frequency.FEATURES, target=frequency.TARGET, idata=fq)
    mu_size = _future_mu(**frame, features=damage.FEATURES, target=DAMAGE_TARGET, idata=dm)
    shape = mu_count.shape  # chain, draw, year
    flat = lambda a: a.reshape(-1, a.shape[-1])[::THIN] if a.ndim == 3 else a.reshape(-1)[::THIN]  # noqa: E731
    mu_count = np.clip(flat(mu_count), frequency.MIN_MU, frequency.MAX_MU)
    loc = np.maximum(flat(mu_size), damage.MIN_MU)
    psi_count = fq.posterior["psi"].values.reshape(-1)[::THIN]
    alpha = fq.posterior["alpha"].values.reshape(-1)[::THIN]
    psi_size = dm.posterior["psi"].values.reshape(-1)[::THIN]
    sigma = dm.posterior["sigma"].values.reshape(-1)[::THIN]
    assert mu_count.shape[0] == len(psi_count) == shape[0] * shape[1] // THIN
    count = np.arange(1, MAX_COUNT + 1)
    out = []
    for k in range(mu_count.shape[1]):
        # Negative binomial with mean mu and dispersion alpha; ``psi`` is the share of the negative binomial part.
        pmf = psi_count[:, None] * nbinom.pmf(
            count[None, :], alpha[:, None], alpha[:, None] / (alpha[:, None] + mu_count[:, [k]])
        )
        out.append(
            {
                "pmf": pmf,
                "loc": loc[:, k],
                "sigma": sigma,
                "psi_size": psi_size,
                "expected": psi_count * mu_count[:, k] * psi_size * np.exp(loc[:, k] + sigma**2 / 2),
            }
        )
    return out


def curves(iso: str) -> pl.DataFrame:
    panel = create_replication_data(CACHE)
    forecast = xr.open_datatree(IDATA / f"climate_economy_{iso.lower()}_forecast.nc")
    covariates = project_future_covariates(
        iso=iso, forecast_idata=forecast, target_years=[TODAY, *YEARS], historical_panel=panel, cache_dir=CACHE
    ).sort("year")
    # Both models read the log of population; the repository's own curve code derives it the same way.
    panel, covariates = frequency._with_ln_population(panel), frequency._with_ln_population(covariates)
    fq, dm = xr.open_datatree(IDATA / "frequency_stage2.nc"), xr.open_datatree(IDATA / "damage_stage2.nc")
    rows = []
    for par, year in zip(parameters(iso, covariates, panel, fq, dm), covariates["year"].to_list(), strict=True):
        draws = len(par["loc"])
        any_loss = par["pmf"].sum(axis=1) * par["psi_size"]
        values = {}
        for period in PERIODS:
            each = solve(lambda u, p=par: exceedance(p, u), draws, 1 / period, any_loss)
            pooled = solve(
                lambda u, p=par, n=draws: np.array([exceedance(p, np.full(n, u[0])).mean()]),
                1,
                1 / period,
                np.array([any_loss.mean()]),
            )
            values[f"once_in_{period}"] = (each, float(pooled[0]))
        values["expected"] = (par["expected"], float(par["expected"].mean()))
        for quantity, (each, pooled) in values.items():
            low, middle, high = np.quantile(each * 1000, [0.055, 0.5, 0.945])
            rows.append(
                {
                    "area": iso,
                    "year": year,
                    "quantity": quantity,
                    "median_usd2025": float(middle),
                    "lb_usd2025": float(low),
                    "ub_usd2025": float(high),
                    "predictive_usd2025": pooled * 1000,
                    "population_millions": float(covariates.filter(pl.col("year") == year)["population"][0]),
                    "gdp_per_capita": float(np.exp(covariates.filter(pl.col("year") == year)["ln_gdp_pc"][0])),
                    "co2_ppm": float(covariates.filter(pl.col("year") == year)["co2"][0]),
                }
            )
    return pl.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for iso in sys.argv[1:]:
        table = curves(iso)
        table.write_csv(RESULTS / f"old_curves_{iso}.csv", float_precision=5)
        shown = table.filter(pl.col("quantity").is_in(["once_in_10", "once_in_100", "expected"])).select(
            "year", "quantity", (pl.col("median_usd2025") / 1e6).round(1).alias("median_musd")
        )
        print(iso, shown.pivot(on="quantity", index="year", values="median_musd"), sep="\n", flush=True)


if __name__ == "__main__":
    main()
