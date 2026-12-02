"""
Task 2 Dec c, step 5: weather-only change of the expected yearly loss from 2023 to a target year, by the delta method and by
the 1 Dec window method, beside the CMIP6 change itself (median model: wettest-5-days change and the cyclone-exposure factor).

Population and income stay at their 2023 values, so only weather moves. Usage:
``pixi run python experiments/fiscal/baseline_check.py [year]``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

import climate_years
import curves

COUNTRIES = ["LAO", "NPL", "CRI", "BFA", "ZMB", "MAR", "IND"]
OUT = Path("results/2026-12-02c-priors-baseline")


def expected(loaded: curves.Curves, iso: str, columns: dict) -> float:
    d = loaded.damage(iso, columns)
    return float((d["p"] * curves.tail.expected_size(d)).mean())


def weather_ratio(loaded: curves.Curves, iso: str, year: int, ssp: int, method: str) -> tuple[float, float, float]:
    """EAL ratio (target weather over observed), median wettest-5-days change, median cyclone exposure factor."""
    case = climate_years.case_for(year, ssp, method=method)
    rng = np.random.default_rng(1)
    models = curves.scenarios.usable_models(case["rain"], loaded.pool, ["dz", "rel_change_mean"])
    picked = [models[i] for i in rng.integers(0, len(models), curves.scenarios.DRAWS)]
    ratios = {key: loaded.storms.ratios(case["storm_warming"], k) for key, k in (("median", 2),)}
    _years, columns, _ = loaded.observed(iso)
    warm, _, relative, factor = curves.scenarios.shift_weather(case, iso, columns, picked, ratios, "central", 0.0)
    return expected(loaded, iso, warm) / expected(loaded, iso, columns), float(np.median(relative)), factor


def main() -> None:
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2030
    loaded = curves.Curves(COUNTRIES)
    rows = []
    for iso in COUNTRIES:
        row = {"ISO": iso, "year": year, "ssp": 2}
        for method in ("window", "delta"):
            ratio, rain, storm = weather_ratio(loaded, iso, year, 2, method)
            row |= {f"eal_ratio_{method}": ratio, f"rx5day_change_{method}": rain, f"cyclone_factor_{method}": storm}
        rows.append(row)
    table = pl.DataFrame(rows)
    table.write_csv(OUT / f"baseline_check_{year}.csv", float_precision=4)
    with pl.Config(tbl_rows=20, tbl_cols=12, tbl_width_chars=200):
        print(table)


if __name__ == "__main__":
    main()
