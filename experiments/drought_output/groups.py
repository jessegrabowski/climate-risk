"""
Task 9 Dec, section 4 groups: income group and aridity tercile per country (for partial pooling of hazard slopes).

Income group (decided with Jan 9 Dec: from real GDP per capita, no classification download): mean real GDP per capita in constant
2015 US$ over 2013-2017 (``data/world_bank.parquet``), cut at the World Bank's FY2017 income-class thresholds for GNI per capita
(low 1,025 or less; lower-middle up to 4,035; upper-middle up to 12,475; high above). Constant-2015-dollar GDP per capita is close
to the 2015 current-dollar figure those thresholds were set on, but this is an approximation, not the official classification.
Aridity tercile: from ``hazards.py`` (mean annual rain / mean annual evapotranspiration; arid = lowest third of countries).

Usage: ``pixi run python -I experiments/drought_output/groups.py``
Output: data/processed/drought_output/groups.parquet
"""

from pathlib import Path

import polars as pl

PROCESSED = Path("data/processed/drought_output")
CUTS = [(1025.0, "low"), (4035.0, "lower_middle"), (12475.0, "upper_middle")]


def main() -> None:
    wb = pl.read_parquet("data/world_bank.parquet").filter(pl.col("year").is_between(2013, 2017))
    gdp = wb.group_by(pl.col("country_code").alias("ISO")).agg(pl.col("gdp_per_cap").mean().alias("gdp_pc_2015usd"))
    group = pl.when(pl.col("gdp_pc_2015usd") <= CUTS[0][0]).then(pl.lit(CUTS[0][1]))
    for cut, name in CUTS[1:]:
        group = group.when(pl.col("gdp_pc_2015usd") <= cut).then(pl.lit(name))
    gdp = gdp.with_columns(group.otherwise(pl.lit("high")).alias("income_group")).filter(
        pl.col("gdp_pc_2015usd").is_not_null()
    )
    aridity = pl.read_parquet(PROCESSED / "hazards.parquet").select("ISO", "aridity", "aridity_tercile").unique("ISO")
    out = aridity.join(gdp, on="ISO", how="left")
    out.write_parquet(PROCESSED / "groups.parquet")
    print("countries with hazards:", out.height, "| with an income group:", out["income_group"].drop_nulls().len())
    print(out.group_by("income_group").len().sort("income_group"))
    print(
        out.drop_nulls("income_group")
        .group_by("income_group", "aridity_tercile")
        .len()
        .sort("income_group", "aridity_tercile")
        .pivot(on="aridity_tercile", index="income_group", values="len")
    )
    print(out.filter(pl.col("ISO").is_in(["MAR", "ZMB", "IND", "BFA", "LAO", "NPL", "CRI"])).sort("ISO"))


if __name__ == "__main__":
    main()
