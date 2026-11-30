"""
Task 2026-11-28d, part 3: does physical drought predict whether EM-DAT records a drought starting in a country-year?

Bernoulli with a logit link, 1981-2023, rows of the published panel: country effects and a random-walk year effect as in
the frequency model, plus four hazards z-scored within country (spi3_min, spi12_min, soil_min and last year's
spi12_min), once area-weighted and once population-weighted. Compared by PSIS-LOO with the same model without them.
The placebo is the same on whether an earthquake is recorded.

Needs: drought/hazards.py. Usage: ``pixi run python experiments/drought/model.py``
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

from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.models.blocks import add_hierarchical_effect
from climate_risk.replication_data import create_replication_data
from climate_risk.sample import sample_or_load

sys.path.insert(0, "experiments/hazard_frequency")

from model import within_country_z
from run import interval

CACHE = Path("data")
TABLE = CACHE / "processed" / "covariates" / "drought" / "drought_country_year.parquet"
FITS = CACHE / "idata" / "drought"
RESULTS = Path("results/2026-11-28d-drought")
ROWS = CACHE / "processed" / "covariates" / "drought"
HAZARDS = ["spi3_min", "spi12_min", "soil_min", "spi12_min_lag"]
WEIGHTINGS = ("popmean", "mean")
OUTCOMES = {"drought": "Drought", "earthquake": "Earthquake"}
CASES = ["BFA", "ZMB", "MAR"]
SAMPLE_KWARGS = {"chains": 4, "draws": 2000, "tune": 1000, "random_seed": 1, "target_accept": 0.95}


def build_panel() -> tuple[pl.DataFrame, int]:
    """Panel rows 1981-2023 with both outcomes and every hazard, and the number of rows lacking a hazard."""
    events = load_emdat_events(CACHE)
    panel = (
        create_replication_data(CACHE)
        .select("ISO", pl.col("date").dt.year().cast(pl.Int64).alias("year"))
        .filter(pl.col("year").is_between(1981, 2023))
    )
    for name, disaster in OUTCOMES.items():
        recorded = (
            events.filter(pl.col("Disaster Type") == disaster)
            .group_by("ISO", pl.col("date").dt.year().cast(pl.Int64).alias("year"))
            .agg(pl.len().alias(name))
        )
        panel = panel.join(recorded, on=["ISO", "year"], how="left").with_columns(
            (pl.col(name).fill_null(0) > 0).cast(pl.Int8).alias(name)
        )
    columns = [f"{hazard}_{weighting}" for weighting in WEIGHTINGS for hazard in HAZARDS]
    joined = panel.join(pl.read_parquet(TABLE), on=["ISO", "year"], how="left")
    assert joined.height == panel.height
    complete = joined.drop_nulls(columns)
    return within_country_z(complete, columns).sort("ISO", "year"), joined.height - complete.height


def build_model(panel: pl.DataFrame, outcome: str, features: list[str]) -> pm.Model:
    """Logistic model of ``outcome`` with country effects, a year random walk and the given hazard columns."""
    iso_idx, isos = pd.factorize(panel["ISO"].to_numpy(), sort=True)
    years = np.arange(panel["year"].min(), panel["year"].max() + 1)
    year_idx = panel["year"].to_numpy() - years[0]
    coords = {"ISO": isos, "year": years, "obs_id": np.arange(panel.height)}
    if features:
        coords["feature"] = features

    with pm.Model(coords=coords) as model:
        country_effect, _, _, _ = add_hierarchical_effect(name="country", group_dim="ISO", use_zerosum_offset=True)
        sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
        step = pm.Normal("year_effect_step", 0.0, 1.0, shape=len(years) - 1)
        curve = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
        linear = country_effect[iso_idx] + curve[year_idx]
        if features:
            beta = pm.Normal("beta", 0.0, 1.0, dims="feature")
            linear = linear + pt.as_tensor(panel.select(features).to_numpy()) @ beta
        probability = pm.Deterministic("p", pm.math.sigmoid(linear), dims="obs_id")
        pm.Bernoulli("y", p=probability, observed=panel[outcome].to_numpy(), dims="obs_id")

    return model


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    panel, dropped = build_panel()
    counts = {
        "rows": panel.height,
        "rows_without_hazards": dropped,
        "countries": panel["ISO"].n_unique(),
        **{f"{name}_country_years": int(panel[name].sum()) for name in OUTCOMES},
    }
    pl.DataFrame([counts]).write_csv(RESULTS / "rows.csv")
    print(counts, flush=True)
    z = [f"{hazard}_{weighting}" for weighting in WEIGHTINGS for hazard in HAZARDS]
    correlations = panel.select(z).to_pandas().corr()
    correlations.to_csv(RESULTS / "hazard_correlations.csv")

    slopes, effects, models, predictions, loos = [], [], [], [], {}
    for outcome in OUTCOMES:
        for label in ("none", *WEIGHTINGS):  # one fit in memory at a time
            features = [] if label == "none" else [f"{hazard}_{label}" for hazard in HAZARDS]
            name = f"{outcome}_{label}"
            print(f"== {name}", flush=True)
            model = build_model(panel, outcome, features)
            idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
            assert np.array_equal(idata["observed_data"]["y"].to_numpy(), panel[outcome].to_numpy())
            loos[name] = az.loo(idata, var_name="y", pointwise=True)
            diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
            models.append(
                {
                    "model": name,
                    "elpd": float(loos[name].elpd),
                    "pareto_k_gt_0.7": int((loos[name].pareto_k > 0.7).sum()),
                    "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                    "max_r_hat": float(diagnostics["r_hat"].max()),
                    "min_ess": float(diagnostics["ess_bulk"].min()),
                }
            )
            posterior = idata["posterior"].to_dataset().stack(s=("chain", "draw"))
            p = posterior["p"].transpose("s", "obs_id").to_numpy()
            mean = p.mean(axis=0)
            if features:
                beta = posterior["beta"].transpose("s", "feature").to_numpy()
                for k, hazard in enumerate(HAZARDS):
                    low, high = interval(beta[:, k])
                    slopes.append(
                        {"model": name, "hazard": hazard, "mean": float(beta[:, k].mean()), "lb": low, "ub": high}
                    )
                # Every hazard one within-country standard deviation drier than usual, against usual, row by row.
                logit = np.log(p) - np.log1p(-p)
                base = logit - beta @ panel.select(features).to_numpy().T
                usual = 1.0 / (1.0 + np.exp(-base))
                dry = 1.0 / (1.0 + np.exp(-(base - beta.sum(axis=1)[:, None])))
                # The lag slope has the opposite sign, so also this year's three hazards alone, last year's as usual.
                this_year = beta[:, [k for k, hazard in enumerate(HAZARDS) if not hazard.endswith("_lag")]].sum(axis=1)
                dry_now = 1.0 / (1.0 + np.exp(-(base - this_year[:, None])))
                for quantity, draws in {
                    "ratio, this year's hazards 1 sd drier": dry_now.mean(axis=1) / usual.mean(axis=1),
                    "odds ratio, this year's hazards 1 sd drier": np.exp(-this_year),
                    "probability, hazards at the country's usual values": usual.mean(axis=1),
                    "probability, all hazards 1 sd drier": dry.mean(axis=1),
                    "ratio": dry.mean(axis=1) / usual.mean(axis=1),
                    "odds ratio, all hazards 1 sd drier": np.exp(-beta.sum(axis=1)),
                }.items():
                    low, high = interval(draws)
                    effects.append(
                        {"model": name, "quantity": quantity, "median": float(np.median(draws)), "lb": low, "ub": high}
                    )
            observed = panel[outcome].to_numpy()
            # How often a country-year with a record gets a higher probability than one without.
            order = np.argsort(np.argsort(mean)) + 1
            hits = int(observed.sum())
            models[-1]["auc_in_sample"] = float(
                (order[observed == 1].sum() - hits * (hits + 1) / 2) / (hits * (len(observed) - hits))
            )
            if outcome == "drought":
                predictions.append(
                    panel.select("ISO", "year", "drought").with_columns(
                        pl.Series("probability", mean), pl.lit(label).alias("model")
                    )
                )
            del idata, model, posterior, p
            gc.collect()

    comparisons = []
    for outcome in OUTCOMES:
        for label in WEIGHTINGS:
            difference = np.asarray(loos[f"{outcome}_{label}"].elpd_i) - np.asarray(loos[f"{outcome}_none"].elpd_i)
            comparisons.append(
                {
                    "model": f"{outcome}_{label}",
                    "against": f"{outcome}_none",
                    "elpd_difference": float(difference.sum()),
                    "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
                }
            )
    everything = pl.concat(predictions)
    everything.write_csv(ROWS / "predictions.csv")  # country-year EM-DAT records stay out of git
    cases = (
        everything.filter(pl.col("ISO").is_in(CASES))
        .group_by("model", "ISO", "drought")
        .agg(pl.len().alias("years"), pl.col("probability").mean(), pl.col("probability").sum().alias("expected"))
        .sort("model", "ISO", "drought")
    )
    cases.write_csv(RESULTS / "case_countries.csv")
    for table, name in ((slopes, "slopes"), (effects, "effects"), (models, "models"), (comparisons, "loo")):
        pl.DataFrame(table).write_csv(RESULTS / f"{name}.csv")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_fmt_str_lengths(60)
    for table in (slopes, effects, comparisons, models):
        print(pl.DataFrame(table), flush=True)
    print(cases, flush=True)
    print(everything.filter(pl.col("ISO").is_in(CASES) & (pl.col("drought") == 1)).sort("ISO", "year", "model"))


if __name__ == "__main__":
    main()
