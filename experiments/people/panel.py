"""
Task 7 Dec: people series (deaths, injured, total affected) for the main-spec panel, built exactly as the damage target is.

The main panel's ``Total_Damage_Adjusted_hydro`` is the sum of the damage of a country-year's hydrometeorological events (flood, storm, wet mass
movement), null when none was recorded and when none of them carries a value. Here the same sum is taken for Deaths, Injured and
Total_Affected with ``emdat_processing.total_damage`` on the same event set, so the rows are the damage model's rows. Nothing in
``climate_risk/`` changes. A series is null where no event in the country-year reports it; ``events_hydro`` (the panel's count) says whether
an event was recorded at all.

Usage: ``pixi run python experiments/people/panel.py`` writes ``results/2026-12-07-people/people_panel.parquet`` and prints the data checks.
"""

import sys

from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "main_spec"))

import datetime as dt

from spec import build_panel

from climate_risk.data.frequency import AGGREGATION_INTERVALS
from climate_risk.data_functions.emdat_processing import (
    HYDROMETEOROLOGICAL,
    EventFilters,
    country_grid,
    event_filter,
    load_emdat_events,
    total_damage,
)

OUT = Path("results/2026-12-07-people")
SERIES = {"Deaths": "deaths", "Injured": "injured", "Total_Affected": "affected"}


def people_series() -> pl.DataFrame:
    filters = EventFilters()
    by_year = load_emdat_events(Path("data")).with_columns(pl.col("date").dt.truncate(AGGREGATION_INTERVALS["annual"]))
    selected = by_year.filter(event_filter(filters))
    grid = country_grid(by_year, window_start=dt.date(filters.start_year, 1, 1))
    hydro = total_damage(selected.filter(pl.col("disaster_class") == HYDROMETEOROLOGICAL), grid)
    return hydro.select(
        "ISO",
        pl.col("date").dt.year().cast(pl.Int32).alias("year"),
        *(pl.col(name).alias(f"{short}_hydro") for name, short in SERIES.items()),
        pl.col("Total_Damage_Adjusted").alias("damage_check"),
    )


def build_people_panel() -> pl.DataFrame:
    panel = build_panel()
    return panel.join(people_series(), on=["ISO", "year"], how="left", maintain_order="left")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = build_people_panel()
    p.write_parquet(OUT / "people_panel.parquet")
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(20)
    print("rows", p.height, "countries", p["ISO"].n_unique(), "years", p["year"].min(), p["year"].max())
    # 1. the damage target is reproduced exactly
    both = p.filter(pl.col("Total_Damage_Adjusted_hydro").is_not_null() | pl.col("damage_check").is_not_null())
    diff = (both["Total_Damage_Adjusted_hydro"].fill_null(0) - both["damage_check"].fill_null(0)).abs().max()
    print("max |panel damage - rebuilt damage| =", diff)
    # 2. structure of each series among country-years with a recorded hydrometeorological event
    event = p.filter(pl.col("hydrological_disasters").fill_null(0) > 0)
    print("country-years with an event:", event.height, "of", p.height)
    rows = []
    for col in ("Total_Damage_Adjusted_hydro", "deaths_hydro", "injured_hydro", "affected_hydro"):
        x = event[col]
        rows.append(
            {
                "series": col,
                "null": int(x.is_null().sum()),
                "zero": int((x.fill_null(-1) == 0).sum()),
                "positive": int((x.fill_null(0) > 0).sum()),
                "share_positive": float((x.fill_null(0) > 0).mean()),
                "median_if_positive": float(x.filter(x > 0).median()),
                "p99_if_positive": float(x.filter(x > 0).quantile(0.99)),
                "max": float(x.max()),
            }
        )
    print(pl.DataFrame(rows))
    # 3. no recorded event but a value (should be none), and events with nothing reported
    print(
        "value without a counted event:",
        {
            c: int(p.filter(pl.col("hydrological_disasters").fill_null(0) == 0, pl.col(c).fill_null(0) > 0).height)
            for c in ("deaths_hydro", "affected_hydro")
        },
    )
    # 4. overlap of the series among event years
    ev = event.with_columns(
        (pl.col("deaths_hydro").fill_null(0) > 0).alias("d"),
        (pl.col("affected_hydro").fill_null(0) > 0).alias("a"),
        (pl.col("Total_Damage_Adjusted_hydro").fill_null(0) > 0).alias("m"),
    )
    print(ev.group_by("d", "a", "m").len().sort("len", descending=True))
    # 5. our two countries
    for iso in ("IND", "VNM"):
        c = event.filter(pl.col("ISO") == iso)
        print(
            iso,
            "event-years",
            c.height,
            {
                n: int((c[n].fill_null(0) > 0).sum())
                for n in ("deaths_hydro", "affected_hydro", "Total_Damage_Adjusted_hydro")
            },
            "mean per year (all panel years) deaths %.0f affected(M) %.2f"
            % (
                p.filter(pl.col("ISO") == iso)["deaths_hydro"].fill_null(0).mean(),
                p.filter(pl.col("ISO") == iso)["affected_hydro"].fill_null(0).mean() / 1e6,
            ),
        )


if __name__ == "__main__":
    main()
