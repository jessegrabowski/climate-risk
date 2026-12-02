"""
Task 2 Dec c, step 7: the loss curves of spec v2 with the delta baseline and the pooled headline, for LAO, CRI, NPL, BFA, MAR,
IND and Southeast Asia, today (2023) and 2030, 2035, 2040, 2050 under SSP2-4.5 and SSP5-8.5, beside the 1 Dec values; and the
expected yearly loss of 2014-23 against the recorded 2014-23 average, by country.

Usage: ``pixi run python experiments/fiscal/curves_v2.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "recovery"))

import curves
import levels

OUT = Path("results/2026-12-02c-priors-baseline")
AREAS = {"LAO": ["LAO"], "CRI": ["CRI"], "NPL": ["NPL"], "BFA": ["BFA"], "MAR": ["MAR"], "IND": ["IND"]}
YEARS = (2030, 2035, 2040, 2050)
SSPS = (2, 5)
KEEP = ["once_in_10", "once_in_50", "once_in_100", "once_in_200", "expected"]
DEC1 = [
    Path("results/2026-12-01b-fiscal-curves/curves.csv"),
    Path("results/2026-12-02-model-comparison/new_curves.csv"),
]
SIZE = {"v1": "data/idata/main_spec/size_skewed_by_size_all.nc", "v2": "data/idata/spec-v2/size_skewed_by_size_all.nc"}
CHANCE = "data/idata/main_spec/all_occurrence_b.nc"


def with_dec1(table: pl.DataFrame) -> pl.DataFrame:
    old = (
        pl.concat([pl.read_csv(p, infer_schema_length=None) for p in DEC1], how="diagonal")
        .unique(["area", "year", "ssp", "quantity"], keep="first")
        .select(
            "area",
            "year",
            "ssp",
            "quantity",
            dec1_median_usd2025="median_usd2025",
            dec1_predictive_usd2025="predictive_usd2025",
            dec1_median_pct_gdp="median_pct_gdp",
            dec1_predictive_pct_gdp="predictive_pct_gdp",
        )
    )
    today_new = table.filter(pl.col("year") == 2023)
    future = table.filter(pl.col("year") != 2023).join(old, on=["area", "year", "ssp", "quantity"], how="left")
    today_old = old.filter(pl.col("year") == 2023).drop("ssp").unique(["area", "quantity"])
    today_new = today_new.drop("ssp").join(today_old.drop("year"), on=["area", "quantity"], how="left")
    return pl.concat([today_new.with_columns(pl.lit(None, pl.Int64).alias("ssp")), future], how="diagonal_relaxed")


def eal_against_record() -> pl.DataFrame:
    """Expected yearly priced loss 2014-23 (each year's own covariates and year effect) against the recorded average."""
    design, recorded, _ = levels.d.damage_design()
    year = design.rows["year"].to_numpy()
    iso = design.rows["ISO"].to_numpy()
    rows = []
    areas = {**AREAS, "sea": curves.scenarios.SEA}
    chance = levels.draws_from(levels_posterior(CHANCE), design, (), levels.DRAWS)
    for label, path in SIZE.items():
        size = levels.draws_from(levels_posterior(path), design, levels.SIZE_SCALARS, levels.DRAWS)
        for area, members in areas.items():
            mine = np.flatnonzero(np.isin(iso, members) & (year >= 2014) & (year <= 2023))
            parts = levels.damage_parts(size, chance, design, mine, held=False)
            expected = (parts["p"] * levels.tail.expected_size(parts)).sum(axis=1) / 10  # thousand US$ per year
            actual = recorded[mine].sum() / 10
            low, middle, high = np.quantile(expected / actual, [0.055, 0.5, 0.945])
            rows.append(
                {
                    "area": area,
                    "spec": label,
                    "recorded_musd_per_year": actual / 1000,
                    "expected_musd_per_year": float(np.median(expected)) / 1000,
                    "ratio_median": float(middle),
                    "ratio_lb": float(low),
                    "ratio_ub": float(high),
                }
            )
    return pl.DataFrame(rows)


def levels_posterior(path: str):
    import run_level

    return run_level.posterior_of(Path(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    loaded = curves.Curves(sorted(set(AREAS) | set(curves.scenarios.SEA)))
    areas = AREAS | {"sea": curves.scenarios.SEA}
    rows, climates = [], {}
    for area, members in areas.items():
        rows += loaded.curve(area, members, None, None)[0]
        for ssp in SSPS:
            for year in YEARS:
                new, info = loaded.curve(area, members, year, ssp)
                rows += new
                climates[info["case"]] = {k: v for k, v in info.items() if k not in ("rain", "spi")}
        print(f"== {area} done", flush=True)
    table = pl.DataFrame(rows, infer_schema_length=None).filter(pl.col("quantity").is_in(KEEP))
    with_dec1(table).write_csv(OUT / "curves-2026-12-02c.csv", float_precision=5)
    pl.DataFrame(list(climates.values())).write_csv(OUT / "climate_cases_delta.csv", float_precision=3)
    ratios = eal_against_record()
    ratios.write_csv(OUT / "eal_2014_23_against_record.csv", float_precision=4)
    with pl.Config(tbl_rows=40, tbl_width_chars=200):
        print(ratios)


if __name__ == "__main__":
    main()
