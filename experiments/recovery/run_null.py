"""
Steps 3 and 4 of task 2 Dec c: the null-hazard scenario and the no-year-effect scenario on spec-v2 counts, one dataset and
one model variant per job.

Scenarios (5 datasets each, truth: draw ``k`` spread over the spec-v2 count posterior as in ``run_level``):
    null     the four hazard slopes are 0 (everything else at the posterior draw)
    noyear   the year effect is 0 (hazard slopes at the draw)

Model variants, each fitted to the same simulated counts:
    base          the spec-v2 count model
    drop_share    without ``tc_share_34kt``
    rain_alone    ``tc_rain_log`` as the only hazard
    within_z      ``tc_rain_log`` as a z-score within each country (as the rain and river hazards are)
    storm_rows    ``tc_rain_log`` standardised over storm years only (no-storm rows at 0) plus a storm-year indicator
    centred_year  year effect written as the random walk itself with a half-normal step sd (step 4 alternative)
    accept99      the base model with target_accept 0.99 (step 4 alternative; a sampler change)

Writes ``results/2026-12-02c-priors-baseline/jobs/<scenario>_<variant>_<k>.csv`` (parameter summary, diagnostics) and saves the
fit to ``data/idata/recovery-v2/``. Usage: ``pixi run python experiments/recovery/run_null.py <scenario>_<variant>_<k> ...``
"""

import sys
import time

from pathlib import Path

import numpy as np
import polars as pl
import pymc as pm
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import design as d
import run_level
import spec_v2

from model import within_country_z
from run import SAMPLE_KWARGS

JOBS = run_level.JOBS
POSITIONS = [0, 5, 10, 15, 19]  # which of the 20 spread truths the five datasets use
SHARE, RAIN, STORM_ANY = "tc_share_34kt", "tc_rain_log", "tc_any"


def truth_and_data(scenario: str, k: int) -> tuple[dict, pl.DataFrame]:
    post = run_level.posterior_of(run_level.COUNT_FIT)
    design, _ = d.counts_design()
    from levels import pick_indices

    index = pick_indices(post, "beta", "rx5day_popmean", common.N_SETS)[POSITIONS[k]]
    truth = run_level.truth_at(post, index, design, "count")
    if scenario == "null":
        for name in d.HAZARDS:
            truth["beta"][design.features.index(name)] = 0.0
    else:
        truth["year_effect"] = np.zeros_like(truth["year_effect"])
        truth["year_effect_sd"] = 0.0
    return truth, common.simulate_counts(np.random.default_rng(4000 + k), truth)


def variant_panel(panel: pl.DataFrame, variant: str) -> tuple[pl.DataFrame, list[str]]:
    features = list(d.LINEAR)
    if variant == "drop_share":
        features.remove(SHARE)
    elif variant == "rain_alone":
        features = [f for f in features if f not in d.HAZARDS or f == RAIN]
    elif variant == "within_z":
        panel = within_country_z(panel, [RAIN])
    elif variant == "storm_rows":
        x = panel[RAIN].to_numpy()
        storm = x > 0
        z = np.where(storm, (x - x[storm].mean()) / x[storm].std(), 0.0)
        panel = panel.with_columns(pl.Series(RAIN, z), pl.Series(STORM_ANY, storm.astype(float)))
        features.append(STORM_ANY)
    return panel, features


def centred_year_model(panel: pl.DataFrame, features: list[str]) -> pm.Model:
    """The count model with the year effect as a random walk written directly (steps ~ Normal(0, year_effect_sd))."""
    import pandas as pd
    import pytensor.tensor as pt

    from climate_risk.models.blocks import add_hierarchical_effect
    from climate_risk.models.frequency import MAX_MU, MIN_MU, TARGET
    from climate_risk.models.identification import _prepare, _year_index

    standardized = _prepare(panel, features, [TARGET])
    iso_idx, isos = pd.factorize(standardized["ISO"], sort=True)
    years, year_idx = _year_index(standardized)
    coords = {"feature": features, "obs_id": np.arange(len(standardized)), "ISO": isos, "year": years}
    X = standardized[[f"{f}__standardized" for f in features]].to_numpy()
    with pm.Model(coords=coords) as model:
        data = pm.Data("X", X, dims=["obs_id", "feature"])
        country_effect, _, _, _ = add_hierarchical_effect(name="country", group_dim="ISO", use_zerosum_offset=True)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, dims="feature")
        sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
        steps = pm.Normal("year_effect_step", mu=0.0, sigma=sd, shape=len(years) - 1)
        year_effect = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(steps)]), dims="year")
        linear = country_effect[iso_idx] + year_effect[year_idx] + data @ beta
        mu = pt.clip(pt.softplus(linear), MIN_MU, MAX_MU)
        psi = pm.Beta("psi", alpha=1.0, beta=1.0)
        alpha = pm.Gamma("alpha", alpha=2.0, beta=spec_v2.ALPHA_RATE)
        pm.ZeroInflatedNegativeBinomial(
            TARGET, psi=psi, mu=mu, alpha=alpha, observed=standardized[TARGET].to_numpy(), dims="obs_id"
        )
    return model


def summarise(idata, truth: dict, features: list[str], label: dict) -> pl.DataFrame:
    post = idata["posterior"]
    out = []
    names = [(n, truth[n], post[n].to_numpy().ravel()) for n in common.SCALARS["count"]]
    for feature in features:
        true = float(truth["beta"][d.LINEAR.index(feature)]) if feature in d.LINEAR else 0.0
        names.append((f"beta[{feature}]", true, post["beta"].sel(feature=feature).to_numpy().ravel()))
    for name, true, values in names:
        low, high = common.hdi(values)
        out.append(
            {
                **label,
                "parameter": name,
                "truth": true,
                "mean": float(values.mean()),
                "sd": float(values.std()),
                "lb": low,
                "ub": high,
                "covered": bool(low <= true <= high),
                "bias": float(values.mean() - true),
            }
        )
    return pl.DataFrame(out)


def run(job: str) -> None:
    parts = job.split("_")
    scenario, variant, number = parts[0], "_".join(parts[1:-1]), parts[-1]
    k = int(number)
    done = JOBS / f"{job}.csv"
    if done.exists():
        return
    started = time.time()
    truth, data = truth_and_data(scenario, k)
    panel, features = variant_panel(data, "base" if variant in ("centred_year", "accept99") else variant)
    kwargs = dict(SAMPLE_KWARGS)
    if variant == "accept99":
        kwargs["target_accept"] = 0.99
    JOBS.mkdir(parents=True, exist_ok=True)
    spec_v2.RECOVERY.mkdir(parents=True, exist_ok=True)
    saved = spec_v2.RECOVERY / f"{job}.nc"
    if saved.exists():  # a rerun after a failure after sampling
        idata = xr.open_datatree(saved).load()
    else:
        model = (
            centred_year_model(panel, features) if variant == "centred_year" else spec_v2.counts_model(panel, features)
        )
        with model:
            idata = pm.sample(progressbar=False, **kwargs)
        idata.to_netcdf(saved)
    table = summarise(idata, truth, features, {"scenario": scenario, "variant": variant, "set": k})
    diagnostics = common.diagnostics(idata)
    extra = {"year_effect_sd_upper89": float(np.quantile(idata["posterior"]["year_effect_sd"].to_numpy(), 0.945))}
    table.with_columns(
        pl.lit(diagnostics["divergences"]).alias("divergences"),
        pl.lit(diagnostics["max_r_hat"]).alias("max_r_hat"),
        pl.lit(diagnostics["min_ess_bulk"]).alias("min_ess_bulk"),
        pl.lit(extra["year_effect_sd_upper89"]).alias("year_effect_sd_upper89"),
        pl.lit(time.time() - started).alias("seconds"),
    ).write_csv(done)
    print("done", job, diagnostics, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
