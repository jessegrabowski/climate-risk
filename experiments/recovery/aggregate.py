"""
Recovery tables from the job files: coverage of the 89% interval, bias against half the posterior sd, the random-start
refits, and the three targeted count scenarios.

Pass rule (fixed in the task): coverage of each parameter's 89% interval between 75% and 100% over the 20 sets, and no
parameter whose mean bias exceeds half its average posterior sd.

Usage: ``pixi run python experiments/recovery/aggregate.py``
"""

import glob

from pathlib import Path

import polars as pl

RESULTS = Path("results/2026-12-02b-prior-recovery")


def load() -> pl.DataFrame:
    files = sorted(glob.glob(str(RESULTS / "jobs" / "*.csv")))
    return pl.concat([pl.read_csv(f, infer_schema_length=None) for f in files], how="diagonal_relaxed")


def rule(table: pl.DataFrame) -> pl.DataFrame:
    """One row per parameter: coverage, mean bias, mean sd, and the two rule checks."""
    out = (
        table.group_by("parameter", maintain_order=True)
        .agg(
            sets=pl.len(),
            coverage=pl.col("covered").mean(),
            mean_bias=pl.col("bias").mean(),
            mean_sd=pl.col("sd").mean(),
            mean_width=pl.col("width").mean(),
            mean_truth=pl.col("truth").mean(),
        )
        .with_columns(bias_over_half_sd=pl.col("mean_bias").abs() / (0.5 * pl.col("mean_sd")))
        .with_columns(
            coverage_ok=(pl.col("coverage") >= 0.75) & (pl.col("coverage") <= 1.0),
            bias_ok=pl.col("bias_over_half_sd") <= 1.0,
        )
        .with_columns(passes=pl.col("coverage_ok") & pl.col("bias_ok"))
    )
    return out


def main() -> None:
    table = load()
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(220)
    jobs = table.group_by("job", "model", "scenario", "dataset").agg(
        pl.col("divergences").first(),
        pl.col("max_r_hat").first(),
        pl.col("min_ess_bulk").first(),
        pl.col("seconds").first(),
    )
    jobs.sort("job").write_csv(RESULTS / "recovery_fits.csv", float_precision=3)
    print(
        "fits done:",
        jobs.height,
        "of 60 (and the first of each kind) ; divergent fits:",
        int((jobs["divergences"] > 0).sum()),
        "; max r_hat",
        float(jobs["max_r_hat"].max()),
    )

    for model, scenario, name in (("size", "main", "damage_main"), ("count", "main", "count_main")):
        mine = table.filter(pl.col("model") == model, pl.col("scenario") == scenario)
        if mine.is_empty():
            continue
        result = rule(mine)
        result.write_csv(RESULTS / f"recovery_{name}.csv", float_precision=4)
        print(
            f"\n{name}: {mine['dataset'].n_unique()} sets",
            result.select("parameter", "coverage", "mean_bias", "mean_sd", "bias_over_half_sd", "passes"),
            sep="\n",
        )

    random_start = table.filter(pl.col("scenario") == "random")
    if not random_start.is_empty():
        datasets = random_start["dataset"].unique().to_list()
        same = table.filter(pl.col("model") == "size", pl.col("scenario") == "main", pl.col("dataset").is_in(datasets))
        both = (
            pl.concat([same, random_start])
            .group_by("scenario", "parameter", maintain_order=True)
            .agg(coverage=pl.col("covered").mean(), mean_bias=pl.col("bias").mean(), mean_sd=pl.col("sd").mean())
        )
        both.write_csv(RESULTS / "recovery_damage_random_start.csv", float_precision=4)
        print("\nrandom starts against main starts, same datasets", both.sort("parameter", "scenario"), sep="\n")
        print(
            random_start.group_by("job")
            .agg(
                pl.col("chain_skew_means").first(),
                pl.col("chain_loc_means").first(),
                pl.col("max_r_hat").first(),
                pl.col("divergences").first(),
            )
            .sort("job")
        )

    for scenario in ("null", "trend", "noyear"):
        mine = table.filter(pl.col("model") == "count", pl.col("scenario") == scenario)
        if mine.is_empty():
            continue
        result = rule(mine)
        result.write_csv(RESULTS / f"recovery_count_{scenario}.csv", float_precision=4)
        print(
            f"\ncount, {scenario}: {mine['dataset'].n_unique()} datasets",
            result.select("parameter", "coverage", "mean_bias", "mean_sd", "mean_truth", "passes"),
            sep="\n",
        )
        extras = [c for c in mine.columns if c.startswith("year_effect_") and c != "year_effect_sd"]
        if extras:
            print(mine.group_by("job").agg([pl.col(c).first() for c in extras]).sort("job"))


if __name__ == "__main__":
    main()
