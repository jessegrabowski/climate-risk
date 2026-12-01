"""
Every curve of the summary: today and 2030, 2035, 2040, 2050 under the four SSPs, case countries and Southeast Asia.

Usage: ``pixi run python experiments/fiscal/all_curves.py``
"""

import sys

from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

import curves

YEARS = (2030, 2035, 2040, 2050)
SSPS = (1, 2, 3, 5)


def main() -> None:
    cases = curves.scenarios.CASE_COUNTRIES
    sea = curves.scenarios.SEA
    loaded = curves.Curves(sorted(set(cases) | set(sea)))
    areas = {c: [c] for c in ["LAO", "NPL", "ZMB", "BFA", "CRI", "MAR"]} | {"sea": sea}
    rows, climates = [], {}
    for area, members in areas.items():
        rows += loaded.curve(area, members, None, None)[0]
        for ssp in SSPS:
            for year in YEARS:
                new, info = loaded.curve(area, members, year, ssp)
                rows += new
                climates[info["case"]] = info
        print(f"== {area} done", flush=True)
        pl.DataFrame(rows, infer_schema_length=None).write_csv(curves.RESULTS / "curves.csv", float_precision=5)
    pl.DataFrame(list(climates.values())).sort("ssp", "year").write_csv(
        curves.RESULTS / "climate_cases.csv", float_precision=3
    )


if __name__ == "__main__":
    main()
