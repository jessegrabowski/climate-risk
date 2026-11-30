"""
Forecast test for the main specification (queue Q4): fit 1990-2010, predict 2011-2023.

As ``hazard_frequency/forecast.py``, with the main specification added and every model refitted on the main-spec rows.
Rain and river flow are z-scored within country using 1990-2010 only; storm rain needs no within-country scaling.
Held-out years use their observed covariates.

Usage: ``pixi run python experiments/main_spec/forecast.py``
"""

import gc
import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from model import build_hazard_model
from run import SAMPLE_KWARGS
from spec import FREQUENCY, IDATA, RESULTS, WITHIN_COUNTRY, build_panel, load_experiment, raw_hazards

from climate_risk.models.frequency import TARGET
from climate_risk.sample import sample_or_load

earlier = load_experiment("hazard_frequency", "forecast", "forecast_test")
TRAIN, TEST, CASES = earlier.TRAIN, earlier.TEST, earlier.CASES
SPECS = {
    "a_no_climate": earlier.SPECS["a_no_climate"],
    "c_rx5day_tc": earlier.SPECS["c_rx5day_tc"],
    "d_published": earlier.SPECS["d_published"],
    "main": FREQUENCY,
}


def split() -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Training and held-out rows, with the within-country covariates scaled by each country's training years."""
    panel = (
        build_panel()
        .drop(WITHIN_COUNTRY)  # scaled over all years there, which would use the held-out ones
        .join(raw_hazards(), on=["ISO", "year"], how="left", maintain_order="left")
        .with_columns(pl.col(TARGET).fill_null(0))
        .filter(pl.col("year").is_between(TRAIN[0], TEST[1]))
    )
    train = panel.filter(pl.col("year") <= TRAIN[1])
    for column in WITHIN_COUNTRY:
        scale = train.group_by("ISO").agg(pl.col(column).mean().alias("mean"), pl.col(column).std().alias("sd"))
        panel = (
            panel.join(scale, on="ISO", how="left", maintain_order="left")
            .with_columns(
                pl.when(pl.col("sd") > 0)
                .then((pl.col(column) - pl.col("mean")) / pl.col("sd"))
                .otherwise(0.0)
                .alias(column)
            )
            .drop("mean", "sd")
        )
    train = panel.filter(pl.col("year") <= TRAIN[1])
    test = panel.filter(pl.col("year") >= TEST[0])
    seen = test.filter(pl.col("ISO").is_in(train["ISO"].unique().implode()))
    return train, seen.sort("ISO", "date"), test.height - seen.height


def main() -> None:
    train, test, dropped = split()
    observed = test[TARGET].to_numpy().astype(int)
    iso = test["ISO"].to_numpy()
    counts = {
        "train_rows": train.height,
        "test_rows": test.height,
        "test_rows_without_training_country": dropped,
        "train_events": int(train[TARGET].sum()),
        "test_events": int(observed.sum()),
    }
    pl.DataFrame([counts]).write_csv(RESULTS / "forecast_rows.csv")
    print(counts, flush=True)

    rng = np.random.default_rng(1)
    pointwise: dict[tuple[str, str], np.ndarray] = {}
    scores, case_rows = [], []
    for name, features in SPECS.items():  # one fit in memory at a time
        print(f"== {name}", flush=True)
        model = build_hazard_model(train, features)
        idata = sample_or_load(str(IDATA / f"forecast_{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
        assert np.array_equal(idata["observed_data"][TARGET].to_numpy(), train[TARGET].to_numpy())
        diverging = int(np.asarray(idata["sample_stats"]["diverging"].values).sum())
        for treatment, (mu, psi, alpha) in earlier.held_out_draws(idata, train, test, features, rng).items():
            density = earlier.log_density(observed, mu, psi, alpha)
            pointwise[name, treatment] = density
            mean = (psi[:, None] * mu).mean(axis=0)
            predicted = earlier.simulate(mu, psi, alpha, rng)
            scores.append(
                {
                    "spec": name,
                    "year_effect": treatment,
                    "log_density": float(density.sum()),
                    "mean_absolute_error": float(np.abs(mean - observed).mean()),
                    "predicted_events": float(mean.sum()),
                    "observed_events": int(observed.sum()),
                    "divergences": diverging,
                }
            )
            for country in CASES:
                mine = iso == country
                if not mine.any():
                    continue
                low, high = np.quantile(predicted[:, mine].sum(axis=1), [0.055, 0.945])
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
        del idata, model, mu, predicted
        gc.collect()

    for row in scores:
        key = (row["spec"], row["year_effect"])
        for other in ("a_no_climate", "c_rx5day_tc"):
            difference = pointwise[key] - pointwise[other, row["year_effect"]]
            row[f"difference_to_{other}"] = float(difference.sum())
            row[f"se_countries_to_{other}"] = earlier.clustered_se(difference, iso)
    pl.DataFrame(scores).write_csv(RESULTS / "forecast_scores.csv")
    pl.DataFrame(case_rows).write_csv(RESULTS / "forecast_case_countries.csv")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(14)
    print(pl.DataFrame(scores), pl.DataFrame(case_rows), sep="\n", flush=True)


if __name__ == "__main__":
    main()
