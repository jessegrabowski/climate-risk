"""
Task 8 Dec, part (a): what EM-DAT has on droughts, 1981-2023 (no modelling).

Per scope (world, then LAO, NPL, ZMB, BFA, CRI, MAR, IND) and period (decades, all years): the number of drought entries,
the share with total damage (adjusted), total affected and deaths recorded, and for the entries that have them the median and
90th percentile of damage (EM-DAT's CPI-adjusted value, US$ as the repo uses it, labelled 2025 US$ in the damage outputs; not
re-deflated here), of affected as a share of the country's population in the entry's start year, and of deaths. An entry is
dated by its start year; a value is "recorded" when not missing (a recorded zero counts and is reported separately).
Percentiles for fewer than 5 entries are marked ``low_n``.

Also checks whether the 7 Dec people series (``experiments/people/panel.py``) contain drought entries.

Usage: ``pixi run python experiments/drought_damage/emdat_coverage.py``
Output: results/2026-12-08-drought-damage/emdat_coverage.csv (EM-DAT-derived: private use only)
"""

import inspect
import sys

from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "people"))

from climate_risk.data_functions.emdat_processing import load_emdat_events  # noqa: E402
from climate_risk.replication_data import create_replication_data  # noqa: E402

CACHE = Path("data")
OUT = Path("results/2026-12-08-drought-damage")
COUNTRIES = ["LAO", "NPL", "ZMB", "BFA", "CRI", "MAR", "IND"]
PERIODS = {
    "1981-1989": (1981, 1989),
    "1990-1999": (1990, 1999),
    "2000-2009": (2000, 2009),
    "2010-2019": (2010, 2019),
    "2020-2023": (2020, 2023),
    "1981-2023": (1981, 2023),
}
MIN_N = 5


def entries() -> pl.DataFrame:
    events = load_emdat_events(CACHE).filter(pl.col("Disaster Type") == "Drought")
    population = create_replication_data(CACHE).select(
        "ISO", pl.col("date").dt.year().cast(pl.Int64).alias("year"), pl.col("population").alias("population_millions")
    )
    out = (
        events.with_columns(pl.col("date").dt.year().cast(pl.Int64).alias("year"))
        .filter(pl.col("year").is_between(1981, 2023))
        .select("DisNo.", "ISO", "year", "Deaths", "Total_Affected", "Total_Damage_Adjusted")
        .join(population, on=["ISO", "year"], how="left")
        .with_columns(
            (pl.col("Total_Damage_Adjusted") * 1000.0).alias("damage_usd"),
            (pl.col("Total_Affected") / (pl.col("population_millions") * 1e6)).alias("affected_share"),
            pl.col("Deaths").cast(pl.Float64).alias("deaths"),
        )
    )
    assert out["DisNo."].n_unique() == out.height
    return out


def summarise(frame: pl.DataFrame, scope: str, period: str) -> dict:
    n = frame.height
    row: dict = {"scope": scope, "period": period, "entries": n}
    for name, column in (("damage", "damage_usd"), ("affected", "Total_Affected"), ("deaths", "deaths")):
        values = frame[column].drop_nulls()
        row[f"n_{name}"] = values.len()
        row[f"share_{name}"] = values.len() / n if n else np.nan
        row[f"n_{name}_zero"] = int((values == 0).sum())
    for name, column, scale in (
        ("damage_usd_bn", "damage_usd", 1e9),
        ("affected_share_of_population", "affected_share", 1.0),
        ("deaths", "deaths", 1.0),
    ):
        values = frame[column].drop_nulls().to_numpy()
        row[f"median_{name}"] = float(np.median(values) / scale) if len(values) else np.nan
        row[f"p90_{name}"] = float(np.quantile(values, 0.9) / scale) if len(values) else np.nan
        row[f"n_for_{name}"] = len(values)
        row[f"low_n_{name}"] = len(values) < MIN_N
    return row


def people_series_check() -> str:
    """Do the 7 Dec people series include drought? Read from the code that builds them."""
    import panel  # experiments/people/panel.py

    source = inspect.getsource(panel.people_series)
    uses_hydro_class = "HYDROMETEOROLOGICAL" in source and "disaster_class" in source
    return f"people_series filters on disaster_class == HYDROMETEOROLOGICAL: {uses_hydro_class}; drought is CLIMATOLOGICAL in emdat_processing"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = entries()
    print(people_series_check(), flush=True)
    print("entries", frame.height, "with population share:", frame["affected_share"].drop_nulls().len(), flush=True)
    rows = []
    for scope in ["WORLD", *COUNTRIES]:
        mine = frame if scope == "WORLD" else frame.filter(pl.col("ISO") == scope)
        for period, (first, last) in PERIODS.items():
            rows.append(summarise(mine.filter(pl.col("year").is_between(first, last)), scope, period))
    table = pl.DataFrame(rows)
    table.write_csv(OUT / "emdat_coverage.csv")
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_fmt_str_lengths(20)
    show = table.select(
        "scope",
        "period",
        "entries",
        pl.col("share_damage").round(2),
        pl.col("share_affected").round(2),
        pl.col("share_deaths").round(2),
        pl.col("median_damage_usd_bn").round(3),
        pl.col("p90_damage_usd_bn").round(3),
        pl.col("median_affected_share_of_population").round(4),
        pl.col("p90_affected_share_of_population").round(4),
        pl.col("median_deaths").round(0),
        pl.col("p90_deaths").round(0),
    )
    print(show)
    print(
        table.filter(pl.col("period") == "1981-2023").select(
            "scope", "n_for_damage_usd_bn", "n_for_affected_share_of_population", "n_for_deaths"
        )
    )


if __name__ == "__main__":
    main()
