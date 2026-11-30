"""
Why does every model over-predict Costa Rica in 2011-2023? (queue Q7b)

1. Its EM-DAT record by five-year block and type, beside all other countries.
2. Its covariates, training years (1990-2010) against held-out years (2011-2023).
3. What moves the prediction: each term's contribution to the linear predictor in the two periods (forecast fit), and the
   expected count when one group of terms is held at its training-period mean.
4. The fit on all years (main specification): fitted against recorded count by block, and the country effect.
5. How unusual the miss is: every country's recorded 2011-2023 total against its predicted 89% range.

Usage: ``pixi run python experiments/main_spec/costa_rica.py`` (after ``fits.py`` and ``forecast.py``)
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from spec import FREQUENCY, HAZARDS, IDATA, build_panel, load_experiment

from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.models.frequency import TARGET
from climate_risk.stats.scaling import standardize

earlier = load_experiment("hazard_frequency", "forecast", "forecast_test")
mine = load_experiment("main_spec", "forecast", "main_forecast")

RESULTS = Path("results/2026-11-30-costa-rica")
ISO = "CRI"
TYPES = ["Flood", "Storm", "Mass movement (wet)"]
GROUPS = {"population and density": ["ln_population", "ln_population_density"],
          "GDP per capita": ["ln_gdp_pc", "square_ln_gdp_pc"], "hazards": HAZARDS}  # fmt: skip


def record() -> None:
    events = load_emdat_events(Path("data")).filter(pl.col("Disaster Type").is_in(TYPES))
    blocks = events.with_columns(year=pl.col("date").dt.year()).filter(pl.col("year").is_between(1981, 2023))
    blocks = blocks.with_columns(block=(1981 + (pl.col("year") - 1981) // 5 * 5))
    here = blocks.filter(pl.col("ISO") == ISO)
    table = here.group_by("block").agg(
        *[(pl.col("Disaster Type") == t).sum().alias(t) for t in TYPES],
        pl.len().alias("all"),
        pl.col("Deaths").median().alias("median_deaths"),
    )
    world = blocks.group_by("block").agg(pl.len().alias("world"))
    neighbours = (
        blocks.filter(pl.col("ISO").is_in(["PAN", "NIC", "HND", "GTM", "SLV"]))
        .group_by("block")
        .agg(pl.len().alias("five_neighbours"))
    )
    out = world.join(table, on="block", how="left").join(neighbours, on="block", how="left").sort("block").fill_null(0)
    out.write_csv(RESULTS / "record_by_block.csv")
    print(out, flush=True)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(14)
    record()

    train, test, _ = mine.split()
    both = pl.concat([train.filter(pl.col("ISO") == ISO), test.filter(pl.col("ISO") == ISO)])
    periods = pl.when(pl.col("year") <= 2010).then(pl.lit("1990-2010")).otherwise(pl.lit("2011-2023"))
    covariates = (
        both.group_by(periods.alias("period"))
        .agg(pl.len().alias("years"), pl.col(TARGET).mean().alias("events_per_year"), pl.col(FREQUENCY).mean())
        .sort("period")
    )
    covariates.write_csv(RESULTS / "covariates_by_period.csv", float_precision=3)
    print(covariates, flush=True)

    scaler, _ = standardize(train.to_pandas(), FREQUENCY)
    with xr.open_datatree(IDATA / "forecast_main.nc") as idata:
        posterior = idata["posterior"].to_dataset().stack(s=("chain", "draw")).transpose("s", ...).load()
    beta = posterior["beta"].sel(feature=FREQUENCY).to_numpy()
    contributions = []
    scaled = {}
    for label, rows in (("1990-2010", train), ("2011-2023", test)):
        frame = rows.filter(pl.col("ISO") == ISO)
        _, z = standardize(frame.to_pandas(), FREQUENCY, transformer_fitted=scaler)
        scaled[label] = z[[f"{f}__standardized" for f in FREQUENCY]].to_numpy()
    for group, features in GROUPS.items():
        at = [FREQUENCY.index(f) for f in features]
        for label, x in scaled.items():
            values = beta[:, at] @ x[:, at].mean(axis=0)
            contributions.append({"term": group, "period": label, "mean": float(values.mean())})
    effect = posterior["country_effect"].sel(ISO=ISO).to_numpy()
    everyone = posterior["country_effect"].to_numpy().mean(axis=0)
    curve = posterior["year_effect"]
    contributions += [
        {"term": "country effect (all periods)", "period": "-", "mean": float(effect.mean())},
        {"term": "year effect", "period": "1990-2010", "mean": float(curve.mean(("s", "year")))},
        {"term": "year effect", "period": "2011-2023", "mean": float(curve.sel(year=2010).mean())},
    ]
    pl.DataFrame(contributions).write_csv(RESULTS / "contributions.csv", float_precision=3)
    print(pl.DataFrame(contributions), flush=True)

    # Expected 2011-2023 total with one group of terms put back to its 1990-2010 mean (year effect held at 2010).
    x = scaled["2011-2023"]
    psi = posterior["psi"].to_numpy()
    held = curve.sel(year=2010).to_numpy()
    totals = []
    for group, features in (("nothing", []), *GROUPS.items()):
        changed = x.copy()
        for f in features:
            changed[:, FREQUENCY.index(f)] = scaled["1990-2010"][:, FREQUENCY.index(f)].mean()
        mu = np.logaddexp(0.0, (effect + held)[:, None] + beta @ changed.T)
        totals.append(
            {"held_at_training_mean": group, "expected_2011_2023": float((psi[:, None] * mu).sum(axis=1).mean())}
        )
    mu = np.logaddexp(0.0, (effect + curve.mean("year").to_numpy())[:, None] + beta @ x.T)
    totals.append({"held_at_training_mean": "year effect at its 1990-2010 average",
                   "expected_2011_2023": float((psi[:, None] * mu).sum(axis=1).mean())})  # fmt: skip
    pl.DataFrame(totals).write_csv(RESULTS / "what_if.csv", float_precision=2)
    print(pl.DataFrame(totals), flush=True)

    # The fit on all years.
    panel = build_panel()
    with xr.open_datatree(IDATA / "frequency_main.nc") as idata:
        full = idata["posterior"].to_dataset().stack(s=("chain", "draw")).transpose("s", ...).load()
    _, z = standardize(panel.to_pandas(), FREQUENCY)
    rows = panel["ISO"].to_numpy() == ISO
    x = z[[f"{f}__standardized" for f in FREQUENCY]].to_numpy()[rows]
    years = panel["year"].to_numpy()[rows]
    linear = (
        full["country_effect"].sel(ISO=ISO).to_numpy()[:, None]
        + full["year_effect"].sel(year=years).transpose("s", "year").to_numpy()
        + full["beta"].sel(feature=FREQUENCY).to_numpy() @ x.T
    )
    fitted = (full["psi"].to_numpy()[:, None] * np.logaddexp(0.0, linear)).mean(axis=0)
    by_block = (
        pl.DataFrame({"year": years, "fitted": fitted, "recorded": panel[TARGET].fill_null(0).to_numpy()[rows]})
        .group_by((1981 + (pl.col("year") - 1981) // 5 * 5).alias("block"))
        .agg(pl.col("recorded", "fitted").sum())
        .sort("block")
    )
    by_block.write_csv(RESULTS / "fit_by_block.csv", float_precision=2)
    ce = full["country_effect"]
    ranks = ce.mean("s").to_series().sort_values(ascending=False)
    print(by_block, f"country effect rank {list(ranks.index).index(ISO) + 1} of {len(ranks)}", flush=True)
    print(f"country effect {float(ce.sel(ISO=ISO).mean()):.2f}; all countries mean {float(ranks.mean()):.2f}, "
          f"sd {float(ranks.std()):.2f}; forecast fit {effect.mean():.2f} vs {everyone.mean():.2f}")  # fmt: skip

    # Every country's held-out total against its predicted range.
    mu, p, alpha = earlier.held_out_draws(
        xr.open_datatree(IDATA / "forecast_main.nc"), train, test, FREQUENCY, np.random.default_rng(1)
    )["held"]
    predicted = earlier.simulate(mu, p, alpha, np.random.default_rng(1))
    iso = test["ISO"].to_numpy()
    observed = test[TARGET].to_numpy()
    out = []
    for country in np.unique(iso):
        here = iso == country
        total = predicted[:, here].sum(axis=1)
        low, high = np.quantile(total, [0.055, 0.945])
        out.append({"ISO": country, "years": int(here.sum()), "observed": int(observed[here].sum()),
                    "predicted": float((p[:, None] * mu[:, here]).sum(axis=1).mean()), "lb": low, "ub": high,
                    "quantile": float((total < observed[here].sum()).mean())})  # fmt: skip
    table = pl.DataFrame(out).sort("quantile")
    # Per-country EM-DAT totals stay out of git.
    table.write_csv(Path("data/processed/forecast_test") / "main_by_country.csv")
    below = table.filter(pl.col("observed") < pl.col("lb"))
    above = table.filter(pl.col("observed") > pl.col("ub"))
    summary = {"countries": table.height, "below_range": below.height, "above_range": above.height,
               "cri_rank_from_most_overpredicted": table["ISO"].to_list().index(ISO) + 1}  # fmt: skip
    pl.DataFrame([summary]).write_csv(RESULTS / "countries_outside_range.csv")
    print(summary, table.head(12), sep="\n")


if __name__ == "__main__":
    main()
