"""Task 7 Dec b: which driver explains the growth: exposure (population, GDP per capita) or climate (weather shift)? SSP2."""

import sys

from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vnm_run as r

from vnm_run import ISO, curves, economy, ssp_paths


def main() -> None:
    c = r.VnmCurves([ISO], spec="v2")
    years, base, _ = c.observed(ISO)
    out = []
    for year in (2000, 2010, 2018, 2023, 2030, 2045, 2055):
        pop = ssp_paths.growth(c.paths, ISO, "SSP2", "population", year) if year != 2023 else 1.0
        inc = ssp_paths.growth(c.paths, ISO, "SSP2", "gdp_per_capita", year) if year != 2023 else 1.0
        full = c.columns(year if year != 2023 else None, 2)
        for name, cols in (
            ("both", full),
            ("exposure_only", economy.moved(base, pop, inc)),
            (
                "climate_only",
                {**full, **{k: base[k] for k in (economy.POPULATION, economy.DENSITY, economy.GDP, economy.SQUARE)}},
            ),
        ):
            lv = curves.country_levels(c.damage(ISO, cols))
            out.append(
                {
                    "year": year,
                    "run": name,
                    "population_growth": pop,
                    "income_growth": inc,
                    "eal": lv["expected"]["predictive"] / 1e3,
                    "once_in_10": lv["once_in_10"]["predictive"] / 1e3,
                    "once_in_100": lv["once_in_100"]["predictive"] / 1e3,
                }
            )
            print(out[-1], flush=True)
    pl.DataFrame(out).write_csv(r.OUT / "drivers.csv", float_precision=4)


if __name__ == "__main__":
    main()
