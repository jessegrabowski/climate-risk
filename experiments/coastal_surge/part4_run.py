"""
Part 4 (and the no-rise side of Part 5): loss curves and scenario tables of the main spec with and without a surge term.

``part4_run.py <base|a|c>``: ``base`` is the frozen main specification (spec-main-2026-11-30, as ``run-country`` uses
for its size/chance fits, spec "v1"); ``a`` adds surge_max_z (counts, damage, size, chance); ``c`` adds
ln_pop_below_water. Sea level is held at today's level. Writes ``results/2026-12-08c-coastal-surge/part4_<key>_*.csv``.
"""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part4_setup import setup

key = sys.argv[1]
if key != "base":
    spec, term = setup(key)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fiscal"))

import curves
import polars as pl
import project

if key != "base":
    project.WEATHER.add(term)
    project.LOSS_VERSIONS = ("b",)

OUT = Path("results/2026-12-08c-coastal-surge")
CASES = [(2030, 2), (2050, 2), (2100, 2), (2030, 5), (2050, 5), (2100, 5)]
AREAS = {"CRI": ["CRI"], "LAO": ["LAO"], "NPL": ["NPL"], "ZMB": ["ZMB"], "BFA": ["BFA"], "sea": project.SEA}


def run_curves() -> None:
    rows = []
    for area, members in AREAS.items():
        loaded = curves.Curves(members, spec="v1")
        members = [m for m in members if m in set(loaded.panel["ISO"].unique())]
        today, _ = loaded.curve(area, members, None, None)
        rows += today
        for year, ssp in CASES:
            ahead, _ = loaded.curve(area, members, year, ssp)
            rows += [r | {"ssp": ssp} for r in ahead]
        print(f"== {area} done", flush=True)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(OUT / f"part4_{key}_curves.csv")


def run_tables() -> None:
    out = OUT / f"part4_{key}_tables"
    countries = sorted({*project.SEA, *project.CASE_COUNTRIES})
    project.project(
        out,
        skewed=True,
        report=countries,
        return_periods=["CRI", "LAO", "NPL", "ZMB", "BFA"],
        region_return_periods=True,
    )


if __name__ == "__main__":
    for stage in sys.argv[2:] or ["curves", "tables"]:
        {"curves": run_curves, "tables": run_tables}[stage]()
