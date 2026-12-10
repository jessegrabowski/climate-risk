"""
Task 9 Dec, section 2: outcomes as deviations from trend, ln(value / trend), per country.

    O1  FAOSTAT gross production value, Agriculture      (constant 2014-2016 US$, in 2025 US$ here)
    O2  FAOSTAT gross production value, Crops
    O3  FAOSTAT gross production value, Livestock
    O4  national-accounts agriculture, forestry and fishing value added (World Bank NV.AGR.TOTL.KD)
    O5  livestock units (stock of cattle, sheep, goats, camels; weights in ``data.py``)

Trend: Theil-Sen line of ln(value) on year (the median of pairwise slopes, robust to the drought years it is meant to expose),
per country and outcome, on the years 1981 to the latest. Three versions:
    full    fitted on every year 1981-latest
    past    expanding: the trend of year t uses years up to t only (at least 10 years, so deviations from 1990)
    frozen  fitted on 1981-2010 and extended unchanged to 2011-latest (the forecast test of section 4)
A country-outcome needs at least 20 years of values.
Also per country: the correlation of O4 with O1 (full-sample deviations, Pearson and Spearman) - low values can mean that
the national accounts are smoothed or estimated.

Usage: ``pixi run python -I experiments/drought_output/outcomes.py``
Output: data/processed/drought_output/outcomes.parquet, results/2026-12-09-drought-output/o4_o1_correlation.csv
"""

from pathlib import Path

import numpy as np
import polars as pl

from scipy.stats import spearmanr, theilslopes

PROCESSED = Path("data/processed/drought_output")
RESULTS = Path("results/2026-12-09-drought-output")
OUTCOMES = {
    "o1": "fao_agriculture_usd2025",
    "o2": "fao_crops_usd2025",
    "o3": "fao_livestock_usd2025",
    "o4": "agri_va_usd2025",
    "o5": "livestock_units",
}
FIRST, FREEZE, MIN_YEARS, MIN_PAST = 1981, 2010, 20, 10
CASES = ["MAR", "ZMB", "IND", "BFA", "LAO", "NPL", "CRI"]


def line(year: np.ndarray, ly: np.ndarray) -> tuple[float, float]:
    slope, intercept, _, _ = theilslopes(ly, year)
    return float(intercept), float(slope)


def deviations(table: pl.DataFrame, name: str, column: str) -> pl.DataFrame:
    rows = []
    for (iso,), g in (
        table.filter(pl.col(column) > 0, pl.col("year") >= FIRST).sort("year").group_by(["ISO"], maintain_order=True)
    ):
        if g.height < MIN_YEARS:
            continue
        year = g["year"].to_numpy().astype(float)
        ly = np.log(g[column].to_numpy())
        a, b = line(year, ly)
        full = ly - (a + b * year)
        train = year <= FREEZE
        if train.sum() >= MIN_YEARS:
            a, b = line(year[train], ly[train])
            frozen = ly - (a + b * year)
        else:
            frozen = np.full(len(year), np.nan)
        past = np.full(len(year), np.nan)
        for i in range(MIN_PAST - 1, len(year)):
            a, b = line(year[: i + 1], ly[: i + 1])
            past[i] = ly[i] - (a + b * year[i])
        rows.append(
            pl.DataFrame(
                {
                    "ISO": iso,
                    "year": year.astype(int),
                    f"{name}_full": full,
                    f"{name}_past": past,
                    f"{name}_frozen": frozen,
                },
                nan_to_null=True,
            )
        )
    return pl.concat(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pl.read_parquet(PROCESSED / "country_year.parquet")
    out = table.select("ISO", "year").filter(pl.col("year") >= FIRST)
    for name, column in OUTCOMES.items():
        out = out.join(deviations(table, name, column), on=["ISO", "year"], how="left")
    out = out.join(table.select("ISO", "year", "agri_share_gdp"), on=["ISO", "year"], how="left").sort("ISO", "year")
    out.write_parquet(PROCESSED / "outcomes.parquet")

    rows = []
    for (iso,), g in out.drop_nulls(["o1_full", "o4_full"]).group_by(["ISO"]):
        if g.height < MIN_YEARS:
            continue
        x, y = g["o1_full"].to_numpy(), g["o4_full"].to_numpy()
        rows.append(
            {
                "ISO": iso,
                "years": g.height,
                "pearson": float(np.corrcoef(x, y)[0, 1]),
                "spearman": float(spearmanr(x, y)[0]),
            }
        )
    corr = pl.DataFrame(rows).sort("ISO")
    corr.write_csv(RESULTS / "o4_o1_correlation.csv")

    pl.Config.set_tbl_rows(30)
    counts = {n: out.filter(pl.col(f"{n}_full").is_not_null())["ISO"].n_unique() for n in OUTCOMES}
    print("countries with each outcome:", counts)
    print(
        "O4 vs O1 deviations, all countries:",
        f"n={corr.height}, median Pearson {corr['pearson'].median():.2f}, quartiles {corr['pearson'].quantile(0.25):.2f} to {corr['pearson'].quantile(0.75):.2f}, share below 0.3: {(corr['pearson'] < 0.3).mean():.0%}",
    )
    print(corr.filter(pl.col("ISO").is_in(CASES)).with_columns(pl.col("pearson", "spearman").round(2)))
    print(
        out.filter(pl.col("ISO") == "MAR", pl.col("year").is_in([2016, 2018, 2020, 2022, 2023, 2024])).select(
            "year",
            *[pl.col(f"{n}_full").round(3) for n in OUTCOMES],
            pl.col("o1_past").round(3),
            pl.col("o4_past").round(3),
        )
    )


if __name__ == "__main__":
    main()
