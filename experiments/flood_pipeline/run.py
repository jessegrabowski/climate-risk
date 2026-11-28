"""
Physical river floods from GloFAS and what EM-DAT lists of them (task 2026-11-28d, part 4; reused by 27b part 4).

One command does everything on the years whose raw daily files and annual maxima are on disk, and picks up new years:

    pixi run python experiments/flood_pipeline/run.py

1. return level: the 5-year Gumbel level per cell from the annual maxima of the available years (provisional until all
   46 years are in);
2. per year, the runs of days above that level in river cells (cached; recomputed if the set of years changes);
3. events: the rule in ``climate_risk.data.flood_events``;
4. people near each event: GHS-POP in the pixels within one pixel (about 5 km) of its cells, same country;
5. matching to EM-DAT floods of the same country: dates overlap, allowing 7 days either side. The same matching with
   every EM-DAT date moved by one year shows how often that happens by chance.

A river cell is one whose return level is at least 100 m3/s. Do not run ``global_annual_stats.py glofas-days`` before
this has run on all years: that step deletes the raw daily files.
"""

import datetime as dt
import json
import logging
import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from climate_risk.data import flood_events as fe
from climate_risk.data import global_stats as gs
from climate_risk.data.global_population import nearest_epoch
from climate_risk.data_functions.emdat_processing import load_emdat_events

sys.path.insert(0, "experiments/recording_anchor")

from earthquakes import country_raster, population

RAW = Path("data/raw/covariates/global/glofas")
ANNUAL = Path("data/processed/covariates/global")
OUT = Path("data/processed/flood")
RESULTS = Path("results/2026-11-28d-flood-pipeline")
CACHE = Path("data")
MIN_LEVEL = 100.0
SLAB = 29  # the files' own chunk length in days
COLUMNS = 7200
EPOCH_DAY = dt.date(1970, 1, 1)
WINDOW = 7
PEOPLE_FLOORS = (0, 10_000, 100_000)
EXAMPLES = [("PAK", 2010), ("THA", 2011), ("PAK", 2022), ("DEU", 2021), ("CHN", 2020), ("BGD", 1988)]
_log = logging.getLogger("flood_pipeline")


def available_years() -> list[int]:
    """Years with both the raw daily file and the finished annual maximum."""
    return [
        year
        for year in range(1980, 2026)
        if (RAW / f"glofas_{year}.nc").exists() and (ANNUAL / f"glofas_{year}.nc").exists()
    ]


def river_levels(years: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row, column (on the 0.05-degree lattice, -180 first) and return level of every river cell."""
    maxima = xr.concat(
        [xr.open_dataset(ANNUAL / f"glofas_{year}.nc")["q_annual_max"] for year in years],
        dim=xr.DataArray(years, dims="year", name="year"),
    )
    level = gs.return_level_from_maxima(maxima.load())
    longitude, latitude = level["longitude"].to_numpy(), level["latitude"].to_numpy()
    assert np.isclose(longitude[0], -179.975) and np.isclose(latitude[0], 89.975), "unexpected river lattice"
    values = level.to_numpy()
    row, column = np.nonzero(values >= MIN_LEVEL)
    return row, column, values[row, column]


def year_runs(year: int, row: np.ndarray, column: np.ndarray, level: np.ndarray) -> pl.DataFrame:
    """Runs of days above the level in one year, with days counted from 1970-01-01."""
    with xr.open_dataset(RAW / f"glofas_{year}.nc") as data:
        longitude = data["longitude"].to_numpy()
        assert np.isclose(longitude[0], -179.975), "the raw file starts at another longitude"
        times = data["valid_time"].to_numpy().astype("datetime64[D]")
        # Each value is the mean of the 24 hours ending at its time stamp, so it belongs to the day before.
        days = (times - np.timedelta64(1, "D")).astype(np.int64)
        assert np.array_equal(np.diff(days), np.ones(len(days) - 1)), f"{year}: days are missing"
        above = np.zeros((len(days), len(row)), dtype=bool)
        for start in range(0, len(days), SLAB):
            slab = data["avg_dis"].isel(valid_time=slice(start, start + SLAB)).to_numpy()
            with np.errstate(invalid="ignore"):
                above[start : start + SLAB] = slab[:, row, column] > level
    wet = np.flatnonzero(above.any(axis=0))
    cell, first, last = fe.runs(above[:, wet])
    return pl.DataFrame({"cell": wet[cell], "first": days[first], "last": days[last]})


def extract(years: list[int]) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """All runs of the available years (cached per year for the current return level) and the river cells."""
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = OUT / "level.json"
    wanted = {"years": years, "min_level": MIN_LEVEL}
    if not stamp.exists() or json.loads(stamp.read_text()) != wanted:
        for old in OUT.glob("runs_*.parquet"):
            old.unlink()
        _log.info("fitting the return level on %d years", len(years))
        row, column, level = river_levels(years)
        np.savez(OUT / "river_cells.npz", row=row, column=column, level=level)
        stamp.write_text(json.dumps(wanted))
    saved = np.load(OUT / "river_cells.npz")
    row, column, level = saved["row"], saved["column"], saved["level"]
    _log.info("%d river cells", len(row))
    parts = []
    for year in years:
        target = OUT / f"runs_{year}.parquet"
        if not target.exists():
            partial = target.with_suffix(".part")
            year_runs(year, row, column, level).write_parquet(partial)
            partial.replace(target)
            _log.info("runs %d done", year)
        parts.append(pl.read_parquet(target))
    return pl.concat(parts), row, column


def build_events(
    pieces: pl.DataFrame, row: np.ndarray, column: np.ndarray, years: list[int]
) -> tuple[pl.DataFrame, np.ndarray]:
    """One row per event with country, first and last day, cells and people near; and the country of each river cell."""
    country, isos = country_raster()
    of_cell = country[row, column]
    kept = fe.episodes(pieces)
    cell = kept["cell"].to_numpy()
    kept = kept.with_columns(
        pl.Series("row", row[cell]), pl.Series("column", column[cell]), pl.Series("country", of_cell[cell])
    ).filter(pl.col("country") >= 0)
    kept = kept.with_columns(pl.Series("event", fe.cluster(kept, COLUMNS)))
    _log.info("%d episodes, %d events", kept.height, kept["event"].n_unique())
    events = kept.group_by("event").agg(
        pl.col("country").first(),
        pl.col("first").min(),
        pl.col("last").max(),
        pl.struct("row", "column").n_unique().alias("cells"),
    )
    events = events.with_columns(
        pl.Series("ISO", isos[events["country"].to_numpy()].astype(str)),
        pl.col("first").cast(pl.Int32).cast(pl.Date).alias("start"),
        pl.col("last").cast(pl.Int32).cast(pl.Date).alias("end"),
    ).with_columns(pl.col("start").dt.year().alias("year"))

    near = []
    members = kept.select("event", "row", "column").unique().join(events.select("event", "year", "country"), on="event")
    for (year,), mine in members.group_by(["year"], maintain_order=True):
        # A run that began in the December before the first year still gets that year's population.
        people = population(nearest_epoch(max(int(year), years[0])))
        around = pl.concat(
            [
                mine.select(
                    "event",
                    "country",
                    (pl.col("row") + down).alias("row"),
                    ((pl.col("column") + across) % COLUMNS).alias("column"),
                )
                for down in (-1, 0, 1)
                for across in (-1, 0, 1)
            ]
        ).unique()
        rows, columns = around["row"].to_numpy(), around["column"].to_numpy()
        same = country[rows, columns] == around["country"].to_numpy()
        near.append(
            around.select("event")
            .with_columns(pl.Series("people", np.where(same, people[rows, columns], 0.0).astype(np.float64)))
            .group_by("event")
            .agg(pl.col("people").sum())
        )
    events = events.join(pl.concat(near), on="event", how="left").drop("country", "first", "last")
    return events.sort("ISO", "start"), np.unique(isos[of_cell[of_cell >= 0]].astype(str))


def listed_floods(first: dt.date, last: dt.date) -> tuple[pl.DataFrame, int]:
    """EM-DAT floods with at least a start month inside the period, and the number lacking a month."""
    floods = load_emdat_events(CACHE).filter(pl.col("Disaster Type") == "Flood")
    rows, undated = [], 0
    for event in floods.iter_rows(named=True):
        year = event["date"].year
        if event["Start Month"] is None:
            undated += first.year <= year <= last.year
            continue
        start = dt.date(year, event["Start Month"], event["Start Day"] or 1)
        end_year, end_month = event["End Year"] or year, event["End Month"] or event["Start Month"]
        if event["End Day"] is None:
            following = dt.date(end_year + end_month // 12, end_month % 12 + 1, 1)
            end = following - dt.timedelta(days=1)
        else:
            end = dt.date(end_year, end_month, event["End Day"])
        if first <= start <= last:
            rows.append(
                {
                    "disno": event["DisNo."],
                    "ISO": event["ISO"],
                    "start": start,
                    "end": max(start, end),
                    "subtype": event["Disaster Subtype"],
                    "deaths": event["Deaths"],
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None), undated


def overlaps(floods: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Every (EM-DAT flood, physical event) pair of one country whose dates overlap within the window."""
    return floods.join(events, on="ISO", suffix="_physical").filter(
        (pl.col("start_physical") <= pl.col("end") + pl.duration(days=WINDOW))
        & (pl.col("end_physical") >= pl.col("start") - pl.duration(days=WINDOW))
    )


def covered(floods: pl.DataFrame, years: list[int]) -> pl.DataFrame:
    """The floods whose whole matching window lies in available years."""
    window = pl.duration(days=WINDOW)
    return floods.filter(
        (pl.col("start") - window).dt.year().is_in(years) & (pl.col("end") + window).dt.year().is_in(years)
    )


def match_table(floods: pl.DataFrame, events: pl.DataFrame, years: list[int]) -> pl.DataFrame:
    """Share of EM-DAT floods and of physical events matched, with the same shares for dates moved by a year."""
    out = []
    for floor in PEOPLE_FLOORS:
        physical = events.filter(pl.col("people") >= floor)
        moved = {
            shift: floods.with_columns(
                pl.col("start").dt.offset_by(f"{shift}y"), pl.col("end").dt.offset_by(f"{shift}y")
            )
            for shift in (-1, 1)
        }
        for subtype in ["all", *sorted(floods["subtype"].drop_nulls().unique())]:
            part = floods if subtype == "all" else floods.filter(pl.col("subtype") == subtype)
            mine = covered(part, years)
            ids = mine["disno"].implode()
            found = overlaps(mine, physical)["disno"].n_unique()
            chance_found, chance_total = 0, 0
            for shifted in moved.values():
                # The same floods, only where the moved window is still inside available years.
                control = covered(shifted.filter(pl.col("disno").is_in(ids)), years)
                chance_found += overlaps(control, physical)["disno"].n_unique()
                chance_total += control.height
            out.append(
                {
                    "people_floor": floor,
                    "subtype": subtype,
                    "emdat_floods": mine.height,
                    "matched": found,
                    "share_matched": found / mine.height if mine.height else None,
                    "share_matched_dates_moved": chance_found / chance_total if chance_total else None,
                }
            )
        pairs = overlaps(floods, physical)
        by_chance = [overlaps(dates, physical)["event"].n_unique() for dates in moved.values()]
        out[-len(floods["subtype"].drop_nulls().unique()) - 1].update(
            {
                "physical_events": physical.height,
                "physical_matched": pairs["event"].n_unique(),
                "physical_matched_dates_moved": float(np.mean(by_chance)),
            }
        )
    return pl.DataFrame(out, infer_schema_length=None)


def main() -> None:
    years = available_years()
    if len(years) < 10:
        raise SystemExit("fewer than ten years available: no return level")
    RESULTS.mkdir(parents=True, exist_ok=True)
    pieces, row, column = extract(years)
    events, river_countries = build_events(pieces, row, column, years)
    events = events.filter(pl.col("year").is_in(years))
    events.write_parquet(OUT / "events.parquet")

    grid = pl.DataFrame({"ISO": river_countries}).join(pl.DataFrame({"year": years}), how="cross")
    counts = events.group_by("ISO", pl.col("year").cast(pl.Int64)).agg(
        pl.len().alias("events"),
        (pl.col("people") >= 10_000).sum().alias("events_10k_people"),
        pl.col("people").sum().alias("people_near_summed"),
    )
    country_year = grid.join(counts, on=["ISO", "year"], how="left").fill_null(0).sort("ISO", "year")
    country_year.write_csv(RESULTS / "country_year.csv")

    floods, undated = listed_floods(dt.date(years[0], 1, 1), dt.date(years[-1], 12, 31))
    table = match_table(floods, events, years)
    table.write_csv(RESULTS / "matching.csv")

    duration = (pl.col("end") - pl.col("start")).dt.total_days() + 1
    description = {
        "years": len(years),
        "year_list": " ".join(str(year) for year in years),
        "river_cells": len(row),
        "river_countries": len(river_countries),
        "events": events.height,
        "median_duration_days": float(events.select(duration.median()).item()),
        "p99_duration_days": float(events.select(duration.quantile(0.99)).item()),
        "longest_days": int(events.select(duration.max()).item()),
        "median_cells": float(events["cells"].median()),
        "largest_cells": int(events["cells"].max()),
        "median_events_per_country_year": float(country_year["events"].median()),
        "mean_events_per_country_year": float(country_year["events"].mean()),
        "share_country_years_without_event": float((country_year["events"] == 0).mean()),
        "emdat_floods_without_month": undated,
    }
    pl.DataFrame([description]).write_csv(RESULTS / "description.csv")

    found = []
    for iso, year in EXAMPLES:
        if year not in years:
            found.append({"ISO": iso, "year": year, "status": "year not downloaded yet"})
            continue
        mine = floods.filter((pl.col("ISO") == iso) & (pl.col("start").dt.year() == year))
        pairs = overlaps(mine, events)
        here = events.filter((pl.col("ISO") == iso) & (pl.col("year") == year))
        top = here.sort("people", descending=True).head(3)
        found.append(
            {
                "ISO": iso,
                "year": year,
                "status": "available",
                "physical_events": here.height,
                "emdat_floods": mine.height,
                "emdat_matched": pairs["disno"].n_unique(),
                "emdat_dates": "; ".join(f"{r['start']} to {r['end']}" for r in mine.iter_rows(named=True)),
                "largest_physical": "; ".join(
                    f"{r['start']} to {r['end']}, {r['cells']} cells, {r['people'] / 1e6:.2f} million people near"
                    for r in top.iter_rows(named=True)
                ),
            }
        )
    pl.DataFrame(found, infer_schema_length=None).write_csv(OUT / "examples.csv")

    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_fmt_str_lengths(400)
    print(description, table, *found, sep="\n", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
