"""
Task 2 Dec c, steps 2 to 4: tables from the job files in ``results/2026-12-02c-priors-baseline/jobs/``.

Rules, fixed in the task:
    step 2 levels   EAL and the 100-year loss of each country: the true value inside the refit's 89% range in at least 75% of
                    the 20 sets, and the median of refit/true between 0.8 and 1.25 (10-year loss and the global total are
                    diagnostics). Parameters: coverage 75 to 100% and mean bias at most half the mean posterior SD.
    step 3 null     a variant removes the bias if the mean tc_rain_log slope over the 5 datasets lies within half a mean
                    posterior SD of 0.
    step 4 no year  non-centred (or other) year effect: divergences, year_effect_sd and hazard slopes recovered.

Usage: ``pixi run python experiments/recovery/aggregate_v2.py``
"""

import sys

from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prior_predictive"))

OUT = Path("results/2026-12-02c-priors-baseline")
JOBS = OUT / "jobs"
COUNTRY_AREAS = ["LAO", "CRI", "NPL", "BFA", "MAR", "IND", "sea"]


def read(pattern: str) -> pl.DataFrame:
    files = sorted(JOBS.glob(pattern))
    return (
        pl.concat([pl.read_csv(f, infer_schema_length=None) for f in files], how="diagonal")
        if files
        else pl.DataFrame()
    )


def parameter_table(table: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    return (
        table.group_by(*by, "parameter", maintain_order=True)
        .agg(
            pl.len().alias("sets"),
            pl.col("covered").mean().alias("coverage"),
            pl.col("bias").mean().alias("mean_bias"),
            pl.col("sd").mean().alias("mean_sd"),
        )
        .with_columns(bias_over_half_sd=pl.col("mean_bias").abs() / (0.5 * pl.col("mean_sd")))
        .with_columns(passes=pl.col("coverage").is_between(0.75, 1.0) & (pl.col("bias_over_half_sd") <= 1.0))
    )


def level_table() -> pl.DataFrame:
    true, refit = read("lvl_*_true.csv"), read("lvl_*_levels.csv")
    if true.is_empty() or refit.is_empty():
        return pl.DataFrame()
    both = true.join(refit, on=["set", "area", "quantity"], suffix="_refit").with_columns(
        covered=(pl.col("lb_refit") <= pl.col("median")) & (pl.col("median") <= pl.col("ub_refit")),
        ratio=pl.when(pl.col("median") > 0).then(pl.col("median_refit") / pl.col("median")),
    )
    out = both.group_by("area", "quantity", maintain_order=True).agg(
        pl.len().alias("sets"),
        pl.col("covered").mean().alias("coverage"),
        pl.col("ratio").median().alias("median_refit_over_true"),
        pl.col("ratio").drop_nulls().len().alias("sets_with_true_above_0"),
    )
    return out.with_columns(
        passes=pl.col("coverage").ge(0.75) & pl.col("median_refit_over_true").is_between(0.8, 1.25),
        direction=pl.when(pl.col("median_refit_over_true") > 1.25)
        .then(pl.lit("refit too high"))
        .when(pl.col("median_refit_over_true") < 0.8)
        .then(pl.lit("refit too low"))
        .otherwise(pl.lit("within 0.8-1.25")),
    )


def main() -> None:
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(220)
    params = read("lvl_*_params.csv")
    if not params.is_empty():
        table = parameter_table(params, ["model"])
        table.write_csv(OUT / "recovery_v2_parameters.csv", float_precision=4)
        print("STEP 2 parameters", table, sep="\n")
        fits = read("lvl_*_fits.csv")
        print(fits.group_by("model").agg(pl.col("divergences").sum(), pl.col("max_r_hat").max(), pl.len()))
    levels = level_table()
    if not levels.is_empty():
        levels.write_csv(OUT / "recovery_v2_levels.csv", float_precision=4)
        print("STEP 2 levels", levels, sep="\n")
    for scenario in ("null", "noyear"):
        table = read(f"{scenario}_*.csv")
        if table.is_empty():
            continue
        slopes = table.filter(pl.col("parameter").str.starts_with("beta[") | (pl.col("parameter") == "year_effect_sd"))
        summary = parameter_table(slopes, ["variant"]).with_columns(
            mean_estimate=pl.col("mean_bias"), within_half_sd=pl.col("bias_over_half_sd") <= 1.0
        )
        diagnostics = table.group_by("variant", "set").agg(
            pl.col("divergences").first(), pl.col("max_r_hat").first(), pl.col("year_effect_sd_upper89").first()
        )
        summary.write_csv(OUT / f"recovery_v2_{scenario}.csv", float_precision=4)
        diagnostics.group_by("variant").agg(
            pl.col("divergences").sum().alias("divergences"),
            pl.col("max_r_hat").max(),
            pl.col("year_effect_sd_upper89").max(),
            pl.len().alias("datasets"),
        ).write_csv(OUT / f"recovery_v2_{scenario}_fits.csv", float_precision=4)
        print(scenario.upper(), summary, sep="\n")
        print(diagnostics.group_by("variant").agg(pl.col("divergences").sum(), pl.col("max_r_hat").max(), pl.len()))


if __name__ == "__main__":
    main()
