"""
The new model's curves (``experiments/fiscal/curves.py``) for India, Morocco and Laos: today and 2030, 2035, 2040, 2050
under SSP1-2.6, SSP2-4.5, SSP3-7.0 and SSP5-8.5.

Usage: ``pixi run python experiments/comparison/new_curves.py``
"""

import sys

from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fiscal"))

import curves

AREAS = ["IND", "MAR", "LAO"]
YEARS = (2030, 2035, 2040, 2050)
SSPS = (1, 2, 3, 5)
RESULTS = Path("results/2026-12-02-model-comparison")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    loaded = curves.Curves(AREAS)
    rows = []
    for area in AREAS:
        rows += loaded.curve(area, [area], None, None)[0]
        for ssp in SSPS:
            for year in YEARS:
                rows += loaded.curve(area, [area], year, ssp)[0]
        print(f"== {area} done", flush=True)
        pl.DataFrame(rows, infer_schema_length=None).write_csv(RESULTS / "new_curves.csv", float_precision=5)


if __name__ == "__main__":
    main()
