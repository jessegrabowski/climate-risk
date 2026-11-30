"""
Match physical flood events to EM-DAT floods by place as well as date (task 2026-11-28e).

A flood's window is the one ``climate_risk.data.model_frame.event_windows`` gives: the GADM units EM-DAT codes it to,
or its whole country. A physical event matches a flood with units if the dates overlap (7 days either side) and at least
one of its river cells lies inside the units or within one cell (about 5 km) of them. Floods with a country-only window
keep the date rule and are reported separately.

Two placebos: the dates moved one year back and forward, and each unit swapped for another unit of the same country and
level, drawn from the five closest in area, that neither contains nor lies inside one of the flood's own units.

Needs ``flood_pipeline/run.py`` to have run. Usage: ``pixi run python experiments/flood_pipeline/place_match.py``
"""

import datetime as dt
import json
import logging
import sys

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl

from rasterio.features import rasterize
from rasterio.transform import from_origin

from climate_risk.data import flood_events as fe
from climate_risk.data.gadm import GADM_LAYER, gadm_path
from climate_risk.data.model_frame import event_windows
from climate_risk.data_functions.emdat_processing import event_geography, event_units, load_emdat_events

sys.path.insert(0, "experiments/flood_pipeline")
sys.path.insert(0, "experiments/recording_anchor")

from earthquakes import HEIGHT, STEP, WIDTH, country_raster
from run import CACHE, COLUMNS, EXAMPLES, OUT, PEOPLE_FLOORS, covered, listed_floods, overlaps

RESULTS = Path("results/2026-11-28e-flood-place-matching")
UNITS = OUT / "unit_cells.npz"
YEARS = list(range(1980, 2026))
SWAP_DRAWS = 20
NEAREST = 5
RESAMPLES = 2000
SEED = 1
_log = logging.getLogger("place_match")


def event_cells(events: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """River-cell indices of every event, as (start offsets, cell indices) in the row order of ``events``."""
    saved = np.load(OUT / "river_cells.npz")
    row, column = saved["row"], saved["column"]
    country, isos = country_raster()
    pieces = pl.concat([pl.read_parquet(OUT / f"runs_{year}.parquet") for year in YEARS])
    kept = fe.episodes(pieces)
    cell = kept["cell"].to_numpy()
    kept = kept.with_columns(
        pl.Series("row", row[cell]),
        pl.Series("column", column[cell]),
        pl.Series("country", country[row[cell], column[cell]]),
    ).filter(pl.col("country") >= 0)
    kept = kept.with_columns(pl.Series("event", fe.cluster(kept, COLUMNS)))
    rebuilt = kept.group_by("event").agg(
        pl.col("country").first(),
        pl.col("first").min().cast(pl.Int32).cast(pl.Date).alias("start"),
        pl.col("last").max().cast(pl.Int32).cast(pl.Date).alias("end"),
        pl.col("cell").unique().alias("members"),
        pl.struct("row", "column").n_unique().alias("cells"),
    )
    rebuilt = rebuilt.with_columns(pl.Series("ISO", isos[rebuilt["country"].to_numpy()].astype(str)))
    # The events must be the ones run.py saved, matched on number and checked on everything else.
    joined = events.join(rebuilt, on="event", how="left", suffix="_new", maintain_order="left")
    for name in ("ISO", "start", "end", "cells"):
        assert joined[name].equals(joined[f"{name}_new"]), f"rebuilt events differ from events.parquet in {name}"
    lengths = joined["members"].list.len().to_numpy().astype(np.int64)
    return np.concatenate([[0], np.cumsum(lengths)]), joined["members"].explode().to_numpy()


def unit_cells(wanted: pl.DataFrame) -> dict[str, dict]:
    """
    Every level-1 and level-2 unit of the countries holding a wanted unit: its river cells, area and country.

    A cell counts for a unit if it, or one of its eight neighbours, has its centre in the unit (a unit too small to hold
    any centre takes the cells it touches).
    """
    saved = np.load(OUT / "river_cells.npz")
    index = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
    index[saved["row"], saved["column"]] = np.arange(len(saved["row"]), dtype=np.int32)
    area_of_row = np.cos(np.radians(90 - (np.arange(HEIGHT) + 0.5) * STEP))
    # A GADM id starts with the code of the country (or disputed area) that holds it.
    codes = sorted({gid.split(".")[0][:3] for gid in wanted["gid"]} | set(wanted["ISO"]))
    units: dict[str, dict] = {}
    for count, code in enumerate(codes, 1):
        rows = gpd.read_file(gadm_path(CACHE), layer=GADM_LAYER, columns=["GID_1", "GID_2"], where=f"GID_0 = '{code}'")
        pixels: dict[tuple[str, int], list[np.ndarray]] = {}
        for first, second, geometry in zip(rows["GID_1"], rows["GID_2"], rows.geometry, strict=True):
            west, south, east, north = geometry.bounds
            left, right = int((west + 180) / STEP), min(int((east + 180) / STEP) + 1, WIDTH)
            top, bottom = int((90 - north) / STEP), min(int((90 - south) / STEP) + 1, HEIGHT)
            options = {
                "out_shape": (bottom - top, right - left),
                "transform": from_origin(-180 + left * STEP, 90 - top * STEP, STEP, STEP),
                "dtype": "uint8",
            }
            mask = rasterize([(geometry, 1)], **options)
            if not mask.any():
                mask = rasterize([(geometry, 1)], all_touched=True, **options)
            down, across = np.nonzero(mask)
            flat = (down + top) * WIDTH + (across + left)
            for level, gid in ((1, first), (2, second)):
                if isinstance(gid, str) and gid:
                    pixels.setdefault((gid, level), []).append(flat)
        for (gid, level), parts in pixels.items():
            flat = np.unique(np.concatenate(parts))
            down, across = flat // WIDTH, flat % WIDTH
            near = [
                index[np.clip(down + i, 0, HEIGHT - 1), (across + j) % WIDTH] for i in (-1, 0, 1) for j in (-1, 0, 1)
            ]
            found = np.unique(np.concatenate(near))
            units[f"{gid}|{level}"] = {
                "code": code,
                "gid": gid,
                "level": level,
                "area": float(area_of_row[down].sum()),
                "cells": found[found >= 0],
            }
        _log.info("%s: units read (%d of %d countries)", code, count, len(codes))
    return units


def path_of(gid: str) -> str:
    return gid.split("_")[0]


def lineage(gid: str) -> list[str]:
    """The unit's own nesting path and those of the units containing it: ``A.1.2_1`` -> ``A.1``, ``A.1.2``."""
    parts = path_of(gid).split(".")
    return [".".join(parts[: length + 1]) for length in range(min(1, len(parts) - 1), len(parts))]


def swap_candidates(own: list[str], units: dict[str, dict], by_country: dict[tuple[str, int], tuple]) -> list:
    """For each of a flood's units, the up to five other units of its country and level closest in area."""
    held = {path_of(units[key]["gid"]) for key in own}
    above = {ancestor for key in own for ancestor in lineage(units[key]["gid"])}
    out = []
    for key in own:
        unit = units[key]
        others, areas = by_country[(unit["code"], unit["level"])]
        found: list[str] = []
        for position in np.argsort(np.abs(areas - np.log(unit["area"])), kind="stable"):
            gid = units[others[position]]["gid"]
            if path_of(gid) in above or any(ancestor in held for ancestor in lineage(gid)):
                continue
            found.append(others[position])
            if len(found) == NEAREST:
                break
        out.append(found)
    return out


def draw_swap(candidates: list[list[str]], rng: np.random.Generator) -> list[str] | None:
    """One distinct replacement per unit, or None if some unit has none left."""
    chosen: list[str] = []
    for position in rng.permutation(len(candidates)):
        free = [key for key in candidates[position] if key not in chosen]
        if not free:
            return None
        chosen.append(free[rng.integers(len(free))])
    return chosen


class Physical:
    """Physical events with their cells, looked up by country and dates."""

    def __init__(self, events: pl.DataFrame, starts: np.ndarray, members: np.ndarray, n_cells: int):
        self.people = events["people"].to_numpy()
        self.first = events["start"].to_physical().to_numpy()
        self.last = events["end"].to_physical().to_numpy()
        self.starts, self.members = starts, members
        self.mask = np.zeros(n_cells, dtype=bool)
        rows: dict[str, list[int]] = {}
        for position, iso in enumerate(events["ISO"]):
            rows.setdefault(iso, []).append(position)
        self.of_country = {iso: np.array(found) for iso, found in rows.items()}

    def in_time(self, iso: str, start: dt.date, end: dt.date) -> np.ndarray:
        """Events of the country whose dates overlap the flood's, allowing 7 days either side."""
        mine = self.of_country.get(iso, np.zeros(0, dtype=int))
        low = (start - dt.date(1970, 1, 1)).days - 7
        high = (end - dt.date(1970, 1, 1)).days + 7
        return mine[(self.first[mine] <= high) & (self.last[mine] >= low)]

    def in_place(self, candidates: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Those candidates with at least one river cell among ``cells``."""
        if not len(candidates) or not len(cells):
            return candidates[:0]
        self.mask[cells] = True
        parts = [self.members[self.starts[i] : self.starts[i + 1]] for i in candidates]
        offsets = np.cumsum([0, *[len(part) for part in parts[:-1]]])
        hit = np.logical_or.reduceat(self.mask[np.concatenate(parts)], offsets)
        self.mask[cells] = False
        return candidates[hit]


def moved(date: dt.date, years: int) -> dt.date:
    return pl.Series([date]).dt.offset_by(f"{years}y").item()  # type: ignore[no-any-return]


def inside_record(start: dt.date, end: dt.date) -> bool:
    return (start - dt.timedelta(days=7)).year >= YEARS[0] and (end + dt.timedelta(days=7)).year <= YEARS[-1]


def best_people(physical: Physical, found: np.ndarray) -> float:
    """Most people near any of the events (-1 if none), so that one number answers every people floor."""
    return float(physical.people[found].max()) if len(found) else -1.0


def score(floods: pl.DataFrame, windows: dict, units: dict, physical: Physical) -> tuple[list[dict], dict]:
    """Per flood, the largest matched event under each rule; and the physical events matched under each rule."""
    grouped: dict[tuple[str, int], list[str]] = {}
    for key, unit in units.items():
        grouped.setdefault((unit["code"], unit["level"]), []).append(key)
    by_country = {group: (found, np.log([units[key]["area"] for key in found])) for group, found in grouped.items()}
    rng = np.random.default_rng(SEED)
    rows, touched = [], {"real": set(), "dates_moved_back": set(), "dates_moved_forward": set()}
    for count, flood in enumerate(floods.iter_rows(named=True), 1):
        if count % 500 == 0:
            _log.info("%d floods scored", count)
        window = windows[flood["disno"]]
        own = [key for key in window["keys"] if key in units]
        placed = window["n_units"] > 0
        cells = np.unique(np.concatenate([units[key]["cells"] for key in own])) if own else np.zeros(0, dtype=int)
        row = {
            "disno": flood["disno"],
            "ISO": flood["ISO"],
            "year": flood["start"].year,
            "subtype": flood["subtype"],
            "window": "units" if placed else "country only",
            "n_units": window["n_units"],
            "units_found": len(own),
            "river_cells": len(cells),
        }
        for name, shift in (("real", 0), ("dates_moved_back", -1), ("dates_moved_forward", 1)):
            start, end = moved(flood["start"], shift), moved(flood["end"], shift)
            if not inside_record(start, end):
                row[name] = row[f"{name}_date_only"] = None
                continue
            timely = physical.in_time(flood["ISO"], start, end)
            found = physical.in_place(timely, cells) if placed else timely
            row[name] = best_people(physical, found)
            row[f"{name}_date_only"] = best_people(physical, timely)
            touched[name].update(found.tolist() if placed else [])
        draws = []
        if placed and own and row["real"] is not None:
            candidates = swap_candidates(own, units, by_country)
            timely = physical.in_time(flood["ISO"], flood["start"], flood["end"])
            for _ in range(SWAP_DRAWS):
                chosen = draw_swap(candidates, rng)
                if chosen is None:
                    break
                other = np.unique(np.concatenate([units[key]["cells"] for key in chosen]))
                draws.append(best_people(physical, physical.in_place(timely, other)))
        row["swapped"] = draws if len(draws) == SWAP_DRAWS else None
        rows.append(row)
    return rows, touched


def interval(values: np.ndarray, countries: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """89% interval of a mean, resampling whole countries."""
    _, group = np.unique(countries, return_inverse=True)
    total, size = np.bincount(group, weights=values), np.bincount(group)
    picks = rng.integers(len(size), size=(RESAMPLES, len(size)))
    means = total[picks].sum(axis=1) / size[picks].sum(axis=1)
    low, high = np.quantile(means, [0.055, 0.945])
    return float(low), float(high)


def table(rows: list[dict]) -> pl.DataFrame:
    """Matched shares and gaps over each placebo, by window kind, people floor and flood type."""
    rng = np.random.default_rng(SEED)
    out = []
    subtypes = ["all", *sorted({row["subtype"] for row in rows if row["subtype"]})]
    for kind in ("units", "country only"):
        for floor in PEOPLE_FLOORS:
            for subtype in subtypes:
                part = [
                    row
                    for row in rows
                    if row["window"] == kind and row["real"] is not None and subtype in ("all", row["subtype"])
                ]
                if not part:
                    continue
                countries = np.array([row["ISO"] for row in part])
                real = np.array([row["real"] >= floor for row in part], dtype=float)
                shifted = np.array(
                    [
                        np.mean(
                            [
                                row[name] >= floor
                                for name in ("dates_moved_back", "dates_moved_forward")
                                if row[name] is not None
                            ]
                        )
                        for row in part
                    ]
                )
                date_moved = np.array(
                    [
                        np.mean(
                            [
                                row[f"{name}_date_only"] >= floor
                                for name in ("dates_moved_back", "dates_moved_forward")
                                if row[name] is not None
                            ]
                        )
                        for row in part
                    ]
                )
                line = {
                    "window": kind,
                    "people_floor": floor,
                    "subtype": subtype,
                    "floods": len(part),
                    "countries": len(np.unique(countries)),
                    "share_matched": real.mean(),
                    "share_date_only": float(np.mean([row["real_date_only"] >= floor for row in part])),
                    "share_date_only_dates_moved": date_moved.mean(),
                    "share_dates_moved": shifted.mean(),
                    "gap_dates": (real - shifted).mean(),
                }
                line["gap_dates_lb"], line["gap_dates_ub"] = interval(real - shifted, countries, rng)
                swappable = np.array([row["swapped"] is not None for row in part])
                if swappable.any():
                    swapped = np.array([np.mean(np.array(row["swapped"]) >= floor) for row in part if row["swapped"]])
                    line["floods_swappable"] = int(swappable.sum())
                    line["share_matched_swappable"] = real[swappable].mean()
                    line["share_units_swapped"] = swapped.mean()
                    line["gap_units"] = (real[swappable] - swapped).mean()
                    line["gap_units_lb"], line["gap_units_ub"] = interval(
                        real[swappable] - swapped, countries[swappable], rng
                    )
                out.append(line)
    return pl.DataFrame(out, infer_schema_length=None)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    events = pl.read_parquet(OUT / "events.parquet")
    floods, undated = listed_floods(dt.date(YEARS[0], 1, 1), dt.date(YEARS[-1], 12, 31))
    floods = covered(floods, YEARS)
    workbook = load_emdat_events(CACHE).filter(pl.col("DisNo.").is_in(floods["disno"].implode()))
    windows = event_windows(workbook, event_geography(workbook))
    coded = event_units(workbook).select("DisNo.", "gid", "admin_level").unique()
    wanted = coded.join(workbook.select("DisNo.", "ISO"), on="DisNo.")

    if UNITS.exists():
        units = np.load(UNITS, allow_pickle=True)["units"].item()
    else:
        units = unit_cells(wanted)
        np.savez(UNITS, units=np.array(units, dtype=object))
    keys: dict[str, list[str]] = {}
    for disno, gid, level in coded.iter_rows():
        keys.setdefault(disno, []).append(f"{gid}|{level}")
    lookup = {
        row["DisNo."]: {"n_units": row["n_units"] or 0, "keys": sorted(keys.get(row["DisNo."], []))}
        for row in windows.iter_rows(named=True)
    }

    events = events.sort("event")
    starts, members = event_cells(events)
    n_cells = len(np.load(OUT / "river_cells.npz")["row"])
    physical = Physical(events, starts, members, n_cells)
    rows, touched = score(floods, lookup, units, physical)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUT / "place_matches.parquet")  # per flood: not in git
    result = table(rows)
    result.write_csv(RESULTS / "matching.csv")

    with_units = [row for row in rows if row["window"] == "units"]
    ratios = [
        {
            "floods": floods.height,
            "emdat_floods_without_month": undated,
            "with_units": len(with_units),
            "country_only": len(rows) - len(with_units),
            "unit_codes": coded.select("gid", "admin_level").unique().height,
            "unit_codes_not_in_gadm": sum(
                f"{gid}|{level}" not in units for gid, level in coded.select("gid", "admin_level").unique().iter_rows()
            ),
            "floods_with_a_unit_missing": sum(row["units_found"] < row["n_units"] for row in with_units),
            "floods_with_no_river_cell": sum(row["river_cells"] == 0 for row in with_units),
            "floods_swappable": sum(row["swapped"] is not None for row in with_units),
            "median_units_per_flood": float(np.median([row["n_units"] for row in with_units])),
        }
    ]
    pl.DataFrame(ratios).write_csv(RESULTS / "windows.csv")

    found = []
    detail = {row["disno"]: row for row in rows}
    for iso, year in EXAMPLES:
        mine = floods.filter((pl.col("ISO") == iso) & (pl.col("start").dt.year() == year))
        here = [detail[disno] for disno in mine["disno"]]
        in_place: set[int] = set()
        for flood in mine.iter_rows(named=True):
            timely = physical.in_time(iso, flood["start"], flood["end"])
            window = lookup[flood["disno"]]
            if window["n_units"]:
                held = [units[key]["cells"] for key in window["keys"] if key in units]
                timely = physical.in_place(timely, np.unique(np.concatenate(held or [np.zeros(0, dtype=int)])))
            in_place.update(timely.tolist())
        found.append(
            {
                "ISO": iso,
                "year": year,
                "emdat_floods": len(here),
                "with_units": sum(row["window"] == "units" for row in here),
                "matched_date_only": sum(row["real_date_only"] >= 0 for row in here),
                "matched": sum(row["real"] >= 0 for row in here),
                "matched_units_swapped_mean": float(
                    sum(np.mean(np.array(row["swapped"]) >= 0) for row in here if row["swapped"])
                ),
                "swappable": sum(row["swapped"] is not None for row in here),
                "physical_events_date_only": overlaps(mine, events)["event"].n_unique(),
                "physical_events_in_window": len(in_place),
            }
        )
    pl.DataFrame(found).write_csv(OUT / "place_examples.csv")
    (OUT / "place_touched.json").write_text(json.dumps({name: len(value) for name, value in touched.items()}))

    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(250)
    print(*ratios, result, pl.DataFrame(found), {name: len(value) for name, value in touched.items()}, sep="\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
