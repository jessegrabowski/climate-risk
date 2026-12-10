"""
Part 5: the c-model (ln_pop_below_water) scenario dial with and without sea-level rise.

``part5_run.py <noslr|slr|high> [curves] [tables]``. Weather years are 1981-2023 as in the dial; ln_pop_below_water uses
2023 population (``slr.py``), grows with the scenario's population path in curve mode, and, for ``slr``, gets the AR6
medium-confidence median rise (``high``: low-confidence 95th percentile) from 2023 to the case's year. ``noslr`` holds
sea level at today's level. Output: ``results/2026-12-08c-coastal-surge/part5_<variant>_{curves,tables}``.
"""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part4_setup import setup

variant = sys.argv[1]
spec, term = setup("c")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fiscal"))

import curves
import economy
import numpy as np
import polars as pl
import project

project.WEATHER.add(term)
project.LOSS_VERSIONS = ("b",)
OUT = Path("results/2026-12-08c-coastal-surge")
cases = pl.read_parquet("data/processed/coastal_surge/part5_pbw_cases.parquet")
FLAGS: list[dict] = []
SERIES = {
    (case, iso): dict(zip(frame["year"].to_list(), frame["ln_pop_below_water"].to_list()))
    for (case, iso), frame in cases.group_by(["case", "ISO"])
}
YEARS: dict[str, np.ndarray] = {}


def series(case: str, iso: str, years: np.ndarray) -> np.ndarray | None:
    """The case's ln_pop_below_water for the country's weather years (the panel's rows, in year order)."""
    if (case, iso) not in SERIES:
        return None
    YEARS[iso] = years
    return np.array([SERIES[case, iso][int(y)] for y in years])


def adjust_observed(iso, years, columns):
    today = series("today (2023)", iso, years)
    return columns if today is None else columns | {term: today}


original_shift = project.shift_weather


def shift_weather(case, iso, observed, picked, ratios, variant_name, follow):
    out = original_shift(case, iso, observed, picked, ratios, variant_name, follow)
    name = case["case"]
    if variant == "high":
        name = f"HIGH {name}"
    chosen = series(name, iso, YEARS[iso]) if (variant != "noslr" and iso in YEARS) else None
    if chosen is not None:
        out[0][term] = chosen
    return out


def moved(observed, population, income):
    columns = original_moved(observed, population, income)
    columns[term] = np.log1p(population * np.expm1(observed[term]))
    return columns


original_moved = economy.moved
project.adjust_observed = adjust_observed
project.shift_weather = shift_weather
economy.moved = moved

AREAS = {"CRI": ["CRI"], "sea": project.SEA}
CURVE_CASES = [(2030, 2), (2050, 2), (2100, 2), (2030, 5), (2050, 5), (2100, 5)]


def run_curves() -> None:
    rows = []
    for area, members in AREAS.items():
        loaded = curves.Curves(members, spec="v1")
        members = [m for m in members if m in set(loaded.panel["ISO"].unique())]
        rows += loaded.curve(area, members, None, None)[0]
        for year, ssp in CURVE_CASES:
            if variant == "high" and year == 2030:
                continue
            rows += [r | {"ssp": ssp} for r in loaded.curve(area, members, year, ssp)[0]]
        print(f"== {area} done", flush=True)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(OUT / f"part5_{variant}_curves.csv")


def run_tables() -> None:
    countries = sorted({*project.SEA, "CRI"})
    project.project(
        OUT / f"part5_{variant}_tables",
        skewed=True,
        report=countries,
        return_periods=["CRI"],
        region_return_periods=True,
    )


if __name__ == "__main__":
    for stage in sys.argv[2:] or ["curves", "tables"]:
        {"curves": run_curves, "tables": run_tables}[stage]()
