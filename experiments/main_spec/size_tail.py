"""
The size of a priced loss: how should very large losses be treated?

The main specification gives ln(loss) a normal spread that is the same for every country-year. Its expected losses are
about 3.5 times the recorded total (queue Q5). In its residuals the spread is smaller where the predicted size is large
(2.3 in the lowest fifth, 1.5 in the highest) and ln(loss) leans to the low side (skew -0.6), so one symmetric spread
puts too much weight on very large losses exactly where means are largest. Four size models, same location (country
effect + covariates + year effect, softplus) as the main specification:

    one_spread       as the main specification (reference)
    spread_by_size   ln(spread) is linear in the predicted location
    skewed           skew-normal ln(loss), one spread
    skewed_by_size   both

Only priced country-years enter: in the hurdle model the chance of a loss and its size share no parameters. Countries
and covariate scaling still come from all rows, so unpriced countries keep their (prior) effects.

Rule, fixed before any of these fits: a model is acceptable if the recorded total loss lies inside the 89% range of
simulated totals (chance from version b) both for all years 1981-2023 and for 2011-2023 predicted from 1990-2010.
Among acceptable models take the best PSIS-LOO; a simpler one within 2 standard errors of it is preferred.

Needs: main_spec/fits.py and unpriced.py. Usage: ``pixi run python experiments/main_spec/size_tail.py``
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
from scipy.stats import norm, skewnorm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from run import SAMPLE_KWARGS, interval
from spec import DAMAGE, IDATA, build_panel, load_experiment

from climate_risk.models.blocks import add_hierarchical_effect
from climate_risk.models.damage import MIN_MU, TARGET
from climate_risk.sample import sample_or_load
from climate_risk.stats.scaling import standardize

unpriced = load_experiment("main_spec", "unpriced", "unpriced")

RESULTS = Path("results/2026-11-30-large-losses")
CENTRE = 11.5  # a loss location near the middle of the data (ln thousand US$); where ``spread`` is read
# The spread follows the location only inside this range (the data's lie inside it); it also keeps a chain that starts
# far from the data from overflowing.
SPAN = (6.5, 18.5)
MODELS = {
    "one_spread": {"by_size": False, "skewed": False},
    "spread_by_size": {"by_size": True, "skewed": False},
    "skewed": {"by_size": False, "skewed": True},
    "skewed_by_size": {"by_size": True, "skewed": True},
}
# Sampler choices, each made after a chain failed to converge; none changes a model except the skew bound.
# Size-dependent spread: a chain started near zero stayed far from the others (r_hat 1.5), so every model starts with
# the location near the data. Skewed models: the likelihood has poor local solutions with the opposite (right-leaning)
# skew and near zero skew, with total log likelihood 40 or more below the left-leaning one, and single chains that
# reach one stay. The skew prior is therefore truncated at SKEW_BELOW (converged posteriors lie between about -3 and
# -2) and the chains start near the good solution. The sampler's default jitter, uniform on [-1, 1], is applied only to
# the parameters not given a start (all of them need some: at exactly zero a country without priced rows has a zero
# gradient, which the sampler rejects). Because the skewed chains share part of their start, their agreement says
# little about other solutions; the likelihood comparison does.
SKEW_BELOW = -0.5
CAREFUL = {"target_accept": 0.99}
START = {"country_effect_loc": CENTRE}
SKEWED_START = {"country_effect_loc": 12.3, "sigma": 3.5, "skew": -2.5}
SKEWED_TUNE = 2000
THIN = 4
SHOWN = ["USA", "CHN", "IND", "JPN", "LAO", "NPL", "CRI", "BFA", "ZMB", "MAR"]


def skew_normal_logp(value, mu, sigma, alpha):
    """
    Skew-normal log density through the stable normal log-CDF.

    ``pm.SkewNormal`` takes ``log(1 + erf(...))``, which is minus infinity a few spreads out on the thin side; chains
    that started or strayed there never moved again.
    """
    z = (value - mu) / sigma
    standard = pm.Normal.dist(0.0, 1.0)
    return pt.log(2.0) - pt.log(sigma) + pm.logp(standard, z) + pm.logcdf(standard, alpha * z)


def skew_normal_random(mu, sigma, alpha, rng=None, size=None):
    delta = alpha / np.sqrt(1 + alpha**2)
    first, second = rng.standard_normal(size), rng.standard_normal(size)
    return mu + sigma * (delta * np.abs(first) + np.sqrt(1 - delta**2) * second)


def size_model(
    panel: pl.DataFrame,
    *,
    by_size: bool,
    skewed: bool,
    country_spread: bool = False,
    loc_prior: tuple[float, float] = (0.0, 1.0),
) -> pm.Model:
    """
    ln(loss) of the priced rows of ``panel``; countries, years and scaling come from all of its rows.

    ``country_spread`` adds a hierarchical country term to ln(spread). ``loc_prior`` is the (mean, sd) of the normal prior
    of the country effects' location; spec v2 uses (12, 3).
    """
    _, scaled = standardize(panel.to_pandas(), DAMAGE)
    iso_idx, isos = pd.factorize(scaled["ISO"], sort=True)
    row_years = scaled["year"].to_numpy().astype(int)
    years = np.arange(row_years.min(), row_years.max() + 1)
    priced = scaled["priced"].to_numpy()
    X = scaled.loc[priced, [f"{f}__standardized" for f in DAMAGE]].to_numpy()
    observed = np.log(scaled.loc[priced, TARGET].to_numpy())
    coords = {"feature": DAMAGE, "obs_id": np.arange(priced.sum()), "ISO": isos, "year": years}
    with pm.Model(coords=coords) as model:
        data = pm.Data("X", X, dims=["obs_id", "feature"])
        country_effect, _, _, _ = add_hierarchical_effect(
            name="country", loc_mu=loc_prior[0], loc_sigma=loc_prior[1], group_dim="ISO", use_zerosum_offset=True
        )
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, dims="feature")
        sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
        step = pm.Normal("year_effect_step", mu=0.0, sigma=1.0, shape=len(years) - 1)
        walk = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
        latent = country_effect[iso_idx[priced]] + data @ beta + walk[row_years[priced] - years.min()]
        mu = pt.clip(pt.softplus(latent), MIN_MU, np.inf)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        spread = sigma
        if by_size:
            slope = pm.Normal("spread_slope", mu=0.0, sigma=0.2)
            spread = sigma * pt.exp(slope * (pt.clip(mu, *SPAN) - CENTRE))
        if country_spread:
            sd_spread = pm.HalfNormal("country_spread_sd", sigma=0.3)
            offset = pm.Normal("country_spread_offset", mu=0.0, sigma=1.0, dims="ISO")
            own = pm.Deterministic("country_spread", sd_spread * offset, dims="ISO")
            spread = spread * pt.exp(own[iso_idx[priced]])
        if skewed:
            alpha = pm.TruncatedNormal("skew", mu=0.0, sigma=3.0, upper=SKEW_BELOW)
            pm.CustomDist(
                "ln_loss",
                mu,
                spread,
                alpha,
                logp=skew_normal_logp,
                random=skew_normal_random,
                observed=observed,
                dims="obs_id",
            )
        else:
            pm.Normal("ln_loss", mu=mu, sigma=spread, observed=observed, dims="obs_id")
    return model


def parts(idata, rows: pl.DataFrame, scaling_rows: pl.DataFrame, thin: int = 1) -> dict[str, np.ndarray]:
    """Draws x rows of location, spread and skew of ln(loss) for any rows."""
    mu = np.maximum(np.logaddexp(0.0, unpriced.linear(idata, rows, scaling_rows)[::thin]), MIN_MU)
    posterior = idata["posterior"]
    spread = unpriced.draws_of(idata, "sigma")[::thin][:, None] * np.ones_like(mu)
    if "spread_slope" in posterior:
        spread = spread * np.exp(
            unpriced.draws_of(idata, "spread_slope")[::thin][:, None] * (np.clip(mu, *SPAN) - CENTRE)
        )
    if "country_spread" in posterior:
        own = posterior["country_spread"].stack(s=("chain", "draw")).transpose("s", "ISO")
        column = own.indexes["ISO"].get_indexer(rows["ISO"].to_numpy())
        assert (column >= 0).all()
        spread = spread * np.exp(own.to_numpy()[::thin][:, column])
    alpha = unpriced.draws_of(idata, "skew")[::thin][:, None] if "skew" in posterior else np.zeros((len(mu), 1))
    return {"mu": mu, "spread": spread, "alpha": alpha}


def expected_size(p: dict[str, np.ndarray]) -> np.ndarray:
    """Mean loss (thousand US$): E[exp(X)] of a (skew-)normal X; with no skew this is exp(mu + spread^2 / 2)."""
    delta = p["alpha"] / np.sqrt(1 + p["alpha"] ** 2)
    return 2 * np.exp(p["mu"] + p["spread"] ** 2 / 2) * norm.cdf(delta * p["spread"])


def log_density(p: dict[str, np.ndarray], ln_loss: np.ndarray) -> np.ndarray:
    """Per row, the log of the posterior mean density of ln(loss)."""
    z = (ln_loss - p["mu"]) / p["spread"]
    each = np.log(2) + norm.logpdf(z) + norm.logcdf(p["alpha"] * z) - np.log(p["spread"])
    return logsumexp(each, axis=0) - np.log(len(each))


def totals(p: dict[str, np.ndarray], chance: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Per draw: the expected total loss over the rows, and one simulated total (billion US$)."""
    expected = (chance * expected_size(p)).sum(axis=1) / 1e6
    shape = p["mu"].shape
    alpha = np.broadcast_to(p["alpha"], shape)
    delta = alpha / np.sqrt(1 + alpha**2)
    z = delta * np.abs(rng.standard_normal(shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(shape)
    hit = rng.random(shape) < chance
    simulated = (hit * np.exp(p["mu"] + p["spread"] * z)).sum(axis=1) / 1e6
    return expected, simulated


def total_row(name: str, sample: str, p, chance, recorded: float) -> dict:
    expected, simulated = totals(p, chance, np.random.default_rng(1))
    low, high = np.quantile(simulated, [0.055, 0.945])
    return {
        "model": name,
        "sample": sample,
        "recorded_busd": recorded,
        "expected_busd_median": float(np.median(expected)),
        "simulated_busd_median": float(np.median(simulated)),
        "simulated_lb": float(low),
        "simulated_ub": float(high),
        "share_of_simulations_below_recorded": float((simulated < recorded).mean()),
        "recorded_inside_89": bool(low <= recorded <= high),
    }


def check_sampler() -> None:
    """The simulated skew-normal in ``totals`` must have the mean that ``expected_size`` assumes."""
    p = {"mu": np.zeros((1, 1)), "spread": np.ones((1, 1)), "alpha": np.full((1, 1), -3.0)}
    exact = skewnorm(-3.0).expect(np.exp, lb=-20.0, ub=20.0)
    assert np.isclose(expected_size(p)[0, 0], exact, rtol=1e-6), (expected_size(p), exact)
    values = np.array([-4.0, 0.0, 2.0, 12.0])
    mine = skew_normal_logp(values, 0.0, 1.0, -3.0).eval()
    assert np.isfinite(mine).all()
    assert np.allclose(mine[:3], skewnorm(-3.0).logpdf(values[:3]))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    check_sampler()
    panel = unpriced.flags(build_panel())
    observed = panel[TARGET].fill_null(0).to_numpy()
    priced = panel["priced"].to_numpy()
    gdp = np.exp(panel["ln_gdp_pc"].to_numpy()) * panel["population"].to_numpy() * 1e6 / 1e3  # thousand US$
    train, test, _ = unpriced.split_of.split()
    train, test = unpriced.flags(train), unpriced.flags(test)
    happened = test["priced"].to_numpy()
    ln_test = np.log(test.filter(pl.col("priced"))[TARGET].to_numpy())

    with xr.open_datatree(IDATA / "all_occurrence_b.nc") as occurrence:
        chance_all = expit(unpriced.linear(occurrence, panel, panel))[::THIN]
    with xr.open_datatree(IDATA / "forecast_occurrence_b.nc") as occurrence:
        chance_test = expit(unpriced.linear(occurrence, test, train))[::THIN]

    diagnostics_rows, total_rows, calibration, slopes, countries, held = [], [], [], [], [], []
    loos = {}
    for name, options in MODELS.items():  # one fit in memory at a time
        for sample, rows in (("all", panel), ("train", train)):
            print(f"== {name} {sample}", flush=True)
            model = size_model(rows, **options)
            start, extra = START, {}
            if options["skewed"]:
                start = SKEWED_START | ({"spread_slope": -0.09} if options["by_size"] else {})
                jittered = {v for v in model.free_RVs if v.name not in start}
                extra = {"tune": SKEWED_TUNE, "compile_kwargs": {"jitter_rvs": jittered}}
            idata = sample_or_load(
                str(IDATA / f"size_{name}_{sample}.nc"),
                model=model,
                sample_kwargs={**SAMPLE_KWARGS, **CAREFUL, **extra, "initvals": start},
            )
            seen = np.log(rows.filter(pl.col("priced"))[TARGET].to_numpy())
            assert np.allclose(idata["observed_data"]["ln_loss"].to_numpy(), seen)
            free = [v.name for v in model.free_RVs]
            diagnostics = az.summary(idata, var_names=free, kind="diagnostics")
            row = {
                "model": name,
                "sample": sample,
                "priced_rows": len(seen),
                "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                "max_r_hat": float(diagnostics["r_hat"].max()),
                "min_ess_bulk": float(diagnostics["ess_bulk"].min()),
            }
            posterior = idata["posterior"]
            for term in [*DAMAGE, "sigma", "spread_slope", "skew"]:
                if term in DAMAGE:
                    draws = posterior["beta"].sel(feature=term).to_numpy().ravel()
                elif term in posterior:
                    draws = posterior[term].to_numpy().ravel()
                else:
                    continue
                low, high = interval(draws)
                slopes.append(
                    {
                        "model": name,
                        "sample": sample,
                        "term": term,
                        "mean": float(draws.mean()),
                        "lb": low,
                        "ub": high,
                    }
                )
            if sample == "all":
                loo = az.loo(idata, var_name="ln_loss", pointwise=True)
                loos[name] = np.asarray(loo.elpd_i)
                row |= {"elpd": float(loo.elpd), "pareto_k_gt_0.7": int((loo.pareto_k > 0.7).sum())}
                p = parts(idata, panel, panel, THIN)
                total_rows.append(total_row(name, "all years", p, chance_all, float(observed.sum()) / 1e6))
                mean = (chance_all * expected_size(p)).mean(axis=0)
                # Each recorded loss's place in its own predicted distribution.
                mine = {k: (v[:, priced] if v.shape[1] > 1 else v) for k, v in p.items()}
                z = (np.log(observed[priced]) - mine["mu"]) / mine["spread"]
                place = np.zeros(priced.sum())
                for start in range(0, len(z), 100):
                    block = slice(start, start + 100)
                    place += skewnorm.cdf(z[block], mine["alpha"][block]).sum(axis=0)
                place /= len(z)
                calibration += [
                    {"model": name, "point": point, "share_below": float((place < point).mean())}
                    for point in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
                ]
                size = expected_size(p).mean(axis=0)
                row |= {
                    "rows_mean_loss_above_gdp": int((size > gdp).sum()),
                    "largest_mean_loss_over_gdp": float((size / gdp).max()),
                }
                table = panel.select("ISO").with_columns(
                    predicted_busd=pl.Series(mean / 1e6), recorded_busd=pl.Series(observed / 1e6)
                )
                countries += (
                    table.filter(pl.col("ISO").is_in(SHOWN))
                    .group_by("ISO")
                    .agg(pl.sum("predicted_busd", "recorded_busd"))
                    .sort("ISO")
                    .with_columns(model=pl.lit(name))
                    .to_dicts()
                )
            else:
                p = parts(idata, test, train, THIN)
                recorded = float(test[TARGET].fill_null(0).sum()) / 1e6
                total_rows.append(total_row(name, "2011-2023 from 1990-2010", p, chance_test, recorded))
                seen_p = {k: (v[:, happened] if v.shape[1] > 1 else v) for k, v in p.items()}
                held.append((name, log_density(seen_p, ln_test)))
            diagnostics_rows.append(row)
            del idata, model, posterior, p
            gc.collect()
            pl.DataFrame(diagnostics_rows, infer_schema_length=None).write_csv(RESULTS / "models.csv")
            pl.DataFrame(total_rows).write_csv(RESULTS / "totals.csv")
            pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")

    comparisons = []
    reference = dict(held)["one_spread"]
    for name in MODELS:
        if name == "one_spread":
            continue
        for test_name, difference in (
            ("LOO, all priced rows", loos[name] - loos["one_spread"]),
            ("held-out priced sizes 2011-2023", dict(held)[name] - reference),
        ):
            comparisons.append(unpriced.compare(f"{test_name}: {name} minus one_spread", difference, 0 * difference))
    ordered = sorted(loos, key=lambda n: loos[n].sum(), reverse=True)
    comparisons += [
        unpriced.compare(f"LOO, all priced rows: {ordered[0]} minus {other}", loos[ordered[0]], loos[other])
        for other in ordered[1:]
    ]
    pl.DataFrame(comparisons).write_csv(RESULTS / "comparisons.csv")
    pl.DataFrame(calibration).write_csv(RESULTS / "calibration.csv")
    pl.DataFrame(countries).write_csv(RESULTS / "countries.csv")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_fmt_str_lengths(90)
    for table in (diagnostics_rows, total_rows, comparisons, calibration):
        print(pl.DataFrame(table, infer_schema_length=None), flush=True)


if __name__ == "__main__":
    main()
