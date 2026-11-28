"""
How much EM-DAT records of droughts, extreme temperatures and wildfires (task 2026-11-28b). Counts only, no models.

Same event filter as the panel (``EventFilters()``: from 1981, no severity threshold) and the same countries (those
with World Bank indicators). The window closes at the end of 2025, because 2026 is unfinished.

Usage: ``pixi run python experiments/climatological_inventory/inventory.py``
Output: results/2026-11-28-climatological-inventory/*.csv
"""

import logging

from pathlib import Path

import polars as pl

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.config.schema import EventFilters
from climate_risk.data_functions.emdat_processing import event_filter, load_emdat_events
from climate_risk.replication_data import create_replication_data

CACHE = Path("data")
OUT = Path("results/2026-11-28-climatological-inventory")
END_YEAR = 2025
CASES = ["LAO", "NPL", "CRI", "BFA", "ZMB", "MAR"]
PERIODS = {"1981-89": (1981, 1989), "1990-99": (1990, 1999), "2000-09": (2000, 2009), "2010-19": (2010, 2019)}
PERIODS["2020-25"] = (2020, END_YEAR)
GROUPS = ["Drought", "Heat wave", "Cold wave", "Other temperature", "Wildfire", "Flood", "Storm"]
_log = logging.getLogger("climatological_inventory")


def share(condition: pl.Expr) -> pl.Expr:
    """Share of events meeting a condition, counting an unrecorded value as not meeting it."""
    return condition.fill_null(False).mean()


def completeness(events: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Events, countries and the share of events carrying each measure, per group."""
    dated = pl.all_horizontal(pl.col(c).is_not_null() for c in ["Start Month", "Start Day", "End Month", "End Day"])
    months = pl.all_horizontal(pl.col(c).is_not_null() for c in ["Start Month", "End Year", "End Month"])
    return (
        events.group_by(by)
        .agg(
            pl.len().alias("events"),
            pl.col("ISO").n_unique().alias("countries"),
            share(pl.col("Deaths") > 0).alias("with_deaths"),
            share(pl.col("Total_Affected") > 0).alias("with_affected"),
            share(pl.col("Total_Damage") > 0).alias("with_damage"),
            share(dated).alias("with_start_and_end_day"),
            share(months).alias("with_start_and_end_month"),
        )
        .sort(by)
    )


def main() -> None:
    """Build and save every table."""
    OUT.mkdir(parents=True, exist_ok=True)
    panel = create_replication_data(CACHE).filter(pl.col("date").dt.year() <= END_YEAR)
    countries = panel["ISO"].unique().to_list()
    selected = load_emdat_events(CACHE).filter(
        event_filter(EventFilters(end_year=END_YEAR))
        & pl.col("Disaster Type").is_in(["Drought", "Extreme temperature", "Wildfire", "Flood", "Storm"])
    )
    events = selected.filter(pl.col("ISO").is_in(countries))
    year = pl.col("date").dt.year()
    period = pl.when(year <= 1989).then(pl.lit("1981-89"))
    for label, (first, last) in list(PERIODS.items())[1:]:
        period = period.when(year.is_between(first, last)).then(pl.lit(label))
    subtype = pl.col("Disaster Subtype")
    events = events.with_columns(
        period.alias("period"),
        pl.when(pl.col("Disaster Type") != "Extreme temperature")
        .then(pl.col("Disaster Type"))
        .when(subtype.is_in(["Heat wave", "Cold wave"]))
        .then(subtype)
        .otherwise(pl.lit("Other temperature"))
        .alias("group"),
    )
    dropped = selected.filter(~pl.col("ISO").is_in(countries))
    dropped.group_by("Disaster Type").len().sort("Disaster Type").write_csv(OUT / "events_outside_panel.csv")

    # World and region, per period and over all years
    world = events.with_columns(pl.lit("World").alias("Region"))
    both = pl.concat([world, events])
    completeness(both, ["Region", "group", "period"]).write_csv(OUT / "by_region_period.csv")
    completeness(both, ["Region", "group"]).write_csv(OUT / "by_region.csv")
    completeness(events, ["group", "Disaster Subtype"]).write_csv(OUT / "by_subtype.csv")

    # Case countries and Southeast Asia
    sea = resolve_isos(load_place("sea"))
    places = pl.concat(
        [events.filter(pl.col("ISO") == iso).with_columns(pl.lit(iso).alias("place")) for iso in CASES]
        + [events.filter(pl.col("ISO").is_in(sea)).with_columns(pl.lit("sea").alias("place"))]
    )
    completeness(places, ["place", "group", "period"]).write_csv(OUT / "places_period.csv")
    grid = pl.DataFrame({"place": [*CASES, "sea"]}).join(pl.DataFrame({"group": GROUPS}), how="cross")
    grid.join(completeness(places, ["place", "group"]), on=["place", "group"], how="left").with_columns(
        pl.col("events", "countries").fill_null(0)
    ).write_csv(OUT / "places.csv")

    # Top countries
    top = []
    for group in ["Heat wave", "Wildfire"]:
        counted = events.filter(pl.col("group") == group).group_by("ISO", "Country").len()
        ranked = counted.sort(["len", "ISO"], descending=[True, False]).head(10)
        top.append(
            ranked.with_columns(pl.lit(group).alias("group"), (pl.col("len") / counted["len"].sum()).alias("share"))
        )
    pl.concat(top).write_csv(OUT / "top_countries.csv")

    # Drought durations, in days where both days exist and in months where both months exist
    drought = events.filter(pl.col("group") == "Drought").with_columns(
        (
            pl.date(pl.col("End Year"), pl.col("End Month"), pl.col("End Day"))
            - pl.date(pl.col("date").dt.year(), pl.col("Start Month"), pl.col("Start Day"))
        )
        .dt.total_days()
        .add(1)
        .alias("days"),
        ((pl.col("End Year") - pl.col("date").dt.year()) * 12 + pl.col("End Month") - pl.col("Start Month") + 1).alias(
            "months"
        ),
    )
    # A missing start month dates the event to January, so months are only read where the start month is recorded.
    drought.select(
        pl.len().alias("events"),
        pl.col("days").count().alias("with_days"),
        pl.col("days").median().alias("median_days"),
        pl.col("months").count().alias("with_months"),
        pl.col("months").median().alias("median_months"),
        pl.col("months").quantile(0.1).alias("months_q10"),
        pl.col("months").quantile(0.9).alias("months_q90"),
        (pl.col("months") <= 0).sum().alias("months_not_positive"),
        pl.col("days").filter(pl.col("days") <= 0).len().alias("days_not_positive"),
    ).write_csv(OUT / "drought_duration.csv")

    # How thin the country-year table would be
    first_in_country = events.group_by("group", "ISO", year.alias("year")).len()
    thin = []
    for group in GROUPS:
        mine = first_in_country.filter(pl.col("group") == group)
        per_country = mine.group_by("ISO").agg(pl.col("len").sum()).sort("len", descending=True)
        thin.append(
            {
                "group": group,
                "country_years_in_panel": len(countries) * (END_YEAR - 1980),
                "country_years_with_event": mine.height,
                "countries_with_event": per_country.height,
                "countries_with_5_or_more": per_country.filter(pl.col("len") >= 5).height,
                "top_10_share": per_country["len"].head(10).sum() / per_country["len"].sum(),
            }
        )
    pl.DataFrame(thin).write_csv(OUT / "thinness.csv")

    with pl.Config(tbl_rows=80, tbl_cols=12, tbl_width_chars=200, float_precision=2):
        _log.info(f"panel countries {len(countries)}, events {events.height}, outside panel {dropped.height}")
        for name in [
            "by_region",
            "by_subtype",
            "thinness",
            "drought_duration",
            "top_countries",
            "events_outside_panel",
        ]:
            _log.info(f"{name}\n{pl.read_csv(OUT / f'{name}.csv')}")
        counts = pl.read_csv(OUT / "by_region_period.csv")
        for region in ["World", "Africa", "Americas", "Asia", "Europe", "Oceania"]:
            wide = counts.filter(pl.col("Region") == region).pivot(on="period", index="group", values="events")
            _log.info(f"{region}\n{wide.select('group', *PERIODS)}")
        _log.info(f"world completeness by period\n{counts.filter(pl.col('Region') == 'World')}")
        wide = pl.read_csv(OUT / "places.csv")
        _log.info(f"places\n{wide.filter(pl.col('events') > 0)}")
        _log.info(
            f"places by period\n{pl.read_csv(OUT / 'places_period.csv').pivot(on='period', index=['place', 'group'], values='events')}"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
