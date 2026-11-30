"""
Task 2026-11-27b, part 4 (first half): the flood recording curve, and floods added to the shared-against-separate test.

Same model and priors as ``curves.py``, now with three hazards. Flood rows are country-years with at least one physical
GloFAS flood with 10,000 or more people near it. Exposed: mean people near per such flood. Recorded, three ways:

    place   physical floods matched one to one to an EM-DAT flood under the 28e rule (units where EM-DAT names them,
            which is nearly only from 2000, else the country). THE MAIN VERSION, as the task asks.
    date    matched one to one on country and dates only, the same rule in every year
    count   all EM-DAT floods of the country-year, matched or not (how storms are counted)
Pairs are taken closest start dates first, then the physical flood with more people near.

"high" is the part 3 version: only EM-DAT floods with at least 100 deaths.

Needs ``flood_pipeline/run.py`` and ``place_match.py``. Usage: ``pixi run python experiments/recording_anchor/flood_curves.py``
"""

import datetime as dt
import sys

from pathlib import Path

import numpy as np
import polars as pl

from climate_risk.data_functions.emdat_processing import event_units, load_emdat_events
from climate_risk.replication_data import create_replication_data

sys.path.insert(0, "experiments/recording_anchor")
sys.path.insert(0, "experiments/flood_pipeline")

import curves

from place_match import UNITS, YEARS, Physical, event_cells
from run import OUT, covered, listed_floods

CACHE = curves.CACHE
FITS = CACHE / "idata" / "flood_recording"
RESULTS = Path("results/2026-11-30-flood-recording")
ROWS = curves.COVARIATES / "flood_recording_rows.parquet"  # EM-DAT counts per country-year: not in git
HAZARDS = ("storm", "earthquake", "flood")
FLOOR = 10_000
VARIANTS = ("place", "date", "count")


def matched_floods() -> pl.DataFrame:
    """Physical floods (10,000+ people near) with the EM-DAT flood matched to each, under the place and date rules."""
    events = pl.read_parquet(OUT / "events.parquet").sort("event")
    starts, members = event_cells(events)
    physical = Physical(events, starts, members, len(np.load(OUT / "river_cells.npz")["row"]))
    units = np.load(UNITS, allow_pickle=True)["units"].item()
    floods, _ = listed_floods(dt.date(YEARS[0], 1, 1), dt.date(YEARS[-1], 12, 31))
    floods = covered(floods, YEARS)
    workbook = load_emdat_events(CACHE).filter(pl.col("DisNo.").is_in(floods["disno"].implode()))
    keys: dict[str, list[str]] = {}
    for disno, gid, level in event_units(workbook).select("DisNo.", "gid", "admin_level").unique().iter_rows():
        keys.setdefault(disno, []).append(f"{gid}|{level}")

    candidates: dict[str, list[tuple]] = {"place": [], "date": []}
    first = physical.first
    for flood in floods.iter_rows(named=True):
        timely = physical.in_time(flood["ISO"], flood["start"], flood["end"])
        timely = timely[physical.people[timely] >= FLOOR]
        placed = timely
        if flood["disno"] in keys:
            held = [units[key]["cells"] for key in sorted(keys[flood["disno"]]) if key in units]
            placed = physical.in_place(timely, np.unique(np.concatenate(held or [np.zeros(0, dtype=int)])))
        day = (flood["start"] - dt.date(1970, 1, 1)).days
        deaths = flood["deaths"] or 0
        for rule, found in (("place", placed), ("date", timely)):
            candidates[rule] += [
                (abs(int(first[i]) - day), -float(physical.people[i]), flood["disno"], int(i), deaths) for i in found
            ]

    columns = {}
    for rule, pairs in candidates.items():
        taken_flood: set[str] = set()
        recorded = np.zeros(events.height, dtype=np.int64)
        high = np.zeros(events.height, dtype=np.int64)
        taken_event: set[int] = set()
        for _, _, disno, event, deaths in sorted(pairs):
            if disno in taken_flood or event in taken_event:
                continue
            taken_flood.add(disno)
            taken_event.add(event)
            recorded[event] = 1
            high[event] = int(deaths >= curves.DEATHS)
        columns[f"recorded_{rule}"] = recorded
        columns[f"high_{rule}"] = high
    return events.with_columns([pl.Series(name, values) for name, values in columns.items()]).filter(
        pl.col("people") >= FLOOR
    )


def flood_rows() -> pl.DataFrame:
    events = matched_floods()
    listed = (
        load_emdat_events(CACHE)
        .filter(pl.col("Disaster Type") == "Flood")
        .group_by("ISO", pl.col("date").dt.year().cast(pl.Int64).alias("year"))
        .agg(pl.len().alias("recorded_count"), (pl.col("Deaths") >= curves.DEATHS).sum().alias("high_count"))
    )
    table = (
        events.group_by("ISO", pl.col("year").cast(pl.Int64))
        .agg(
            pl.len().alias("physical"),
            pl.col("people").mean().alias("exposed"),
            *[pl.col(f"{kind}_{rule}").sum() for kind in ("recorded", "high") for rule in ("place", "date")],
        )
        .join(listed, on=["ISO", "year"], how="left")
        .with_columns(pl.col("recorded_count", "high_count").fill_null(0))
        .filter(pl.col("year").is_between(int(curves.YEARS[0]), int(curves.YEARS[-1])))
    )
    gdp = (
        create_replication_data(CACHE)
        .select("ISO", pl.col("date").dt.year().cast(pl.Int64).alias("year"), "ln_gdp_pc")
        .drop_nulls()
    )
    joined = table.join(gdp, on=["ISO", "year"], how="left")
    assert joined.height == table.height
    return joined.with_columns(
        pl.col("exposed").clip(lower_bound=curves.MIN_EXPOSED).log().alias("ln_exposed"),
        pl.lit("flood").alias("hazard"),
    )


def build_rows() -> pl.DataFrame:
    """Storm and earthquake rows as in part 2, plus flood rows; one ``recorded_*`` column per counting version."""
    others = curves.build_rows()
    others = others.with_columns(
        [pl.col("recorded").cast(pl.Int64).alias(f"recorded_{v}") for v in VARIANTS]
        + [pl.col("recorded_high").cast(pl.Int64).alias(f"high_{v}") for v in VARIANTS]
    )
    floods = flood_rows()
    missing = floods.filter(pl.col("ln_gdp_pc").is_null())
    floods = floods.drop_nulls("ln_gdp_pc")
    shared = ["hazard", "ISO", "year", "physical", "exposed", "ln_exposed", "ln_gdp_pc"]
    shared += [f"{kind}_{v}" for kind in ("recorded", "high") for v in VARIANTS]
    integers = [c for c in shared if c.startswith(("recorded", "high", "physical"))]
    parts = [t.select(shared).with_columns(pl.col(integers).cast(pl.Int64)) for t in (others, floods)]
    rows = pl.concat(parts, how="vertical_relaxed").sort("hazard", "ISO", "year")
    rows.write_parquet(ROWS)
    rows.group_by("hazard").agg(pl.len().alias("rows"), pl.col(["physical", *integers[1:]]).sum()).sort(
        "hazard"
    ).write_csv(RESULTS / "rows.csv")
    print(f"{missing.height} flood rows without GDP dropped", flush=True)
    return rows


def changes(name: str, logs: np.ndarray) -> list[dict]:
    """Recent over 1981-89 level per hazard, and the ratio of each pair of hazards' changes."""
    change = logs[:, curves.RECENT, :].mean(axis=1) - logs[:, curves.EARLY, :].mean(axis=1)
    out = [
        {"model": name, "quantity": f"{h}: 2015-23 over 1981-89", **curves.summarise(np.exp(change[:, k]))}
        for k, h in enumerate(HAZARDS)
    ]
    for a, b in ((0, 1), (2, 0), (2, 1)):
        label = f"{HAZARDS[a]} change over {HAZARDS[b]} change"
        out.append({"model": name, "quantity": label, **curves.summarise(np.exp(change[:, a] - change[:, b]))})
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    curves.CURVES = RESULTS / "storm_earthquake_inputs"  # keep part 2's own results untouched
    frame = build_rows()
    curves.HAZARDS = HAZARDS
    curves.FITS = FITS
    rows = frame.to_pandas()

    plan = [
        (f"{trend}{'_country' if country else ''}", "recorded_place", dict(trend=trend, country=country))
        for country in (False, True)
        for trend in ("separate", "shared", "common")
    ]
    for v in ("date", "count"):
        plan += [
            (f"{trend}_country_{v}", f"recorded_{v}", dict(trend=trend, country=True))
            for trend in ("separate", "shared", "common")
        ]
    plan += [
        (f"high_{v}{'_country' if country else ''}", f"high_{v}", dict(trend="separate", country=country))
        for v in VARIANTS
        for country in (False, True)
    ]
    logs, loos, info, slopes, levels, changed = {}, {}, [], [], [], []
    for name, column, spec in plan:
        logs[name], loos[name], row, slope = curves.fit(
            name, rows, rows[column].to_numpy().astype(int), RESULTS, **spec
        )
        info.append(row)
        slopes += slope
        levels += [
            {"model": name, "hazard": hazard, "year": int(year), **curves.summarise(np.exp(logs[name][:, t, h]))}
            for h, hazard in enumerate(HAZARDS)
            for t, year in enumerate(curves.YEARS)
        ]
        changed += changes(name, logs[name])
        pl.DataFrame(info).write_csv(RESULTS / "models.csv")
        pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")
        pl.DataFrame(levels).write_csv(RESULTS / "curves.csv")
        pl.DataFrame(changed).write_csv(RESULTS / "changes.csv")

    # Part 3: all listed events minus those with 100+ deaths, on the log scale (independent fits, draws shuffled).
    for v in VARIANTS:
        for suffix in ("", "_country"):
            everything = f"separate{suffix}" if v == "place" else f"separate_country_{v}"
            if v != "place" and suffix == "":
                continue
            high = logs[f"high_{v}{suffix}"]
            order = np.random.default_rng(1).permutation(len(high))
            changed += changes(f"reporting_{v}{suffix}", logs[everything] - high[order])
    pl.DataFrame(changed).write_csv(RESULTS / "changes.csv")

    comparisons = [
        curves.compare(f"{a}{s}", f"separate{s}", loos)
        for s in ("", "_country", "_country_date", "_country_count")
        for a in ("shared", "common")
    ]
    pl.DataFrame(comparisons).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(200)
    pl.Config.set_fmt_str_lengths(60)
    print(pl.DataFrame(changed), pl.DataFrame(comparisons), pl.DataFrame(info), sep="\n", flush=True)


if __name__ == "__main__":
    main()
