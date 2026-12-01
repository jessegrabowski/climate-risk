"""
Back-test of the curves (task 1 Dec b, step 6): fits on 1990-2010 only, set against 2011-2023.

For every test year the curve is built as a forecast would be: the chance and size of a loss from the 1990-2010 fits
(recording held at 2010), the weather drawn from the country's 1990-2010 years, population and income of the test year
itself (as if their path were known). The level of the pooled predictive distribution exceeded with chance 1/N is set
against the recorded loss of that year.

Usage: ``pixi run python experiments/fiscal/backtest.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))

import curves

PERIODS = (2, 5, 10)


def main() -> None:
    candidate, _ = curves.chosen()
    scenarios, tail = curves.scenarios, curves.tail
    train, test, _ = tail.unpriced.split_of.split()
    train, test = tail.unpriced.flags(train), tail.unpriced.flags(test)
    damage = curves.Damage(candidate, train, sample="train")
    hazards = [scenarios.RAIN, scenarios.TC, scenarios.TC_RAIN, scenarios.FLOW]
    areas = {c: [c] for c in ["LAO", "NPL", "ZMB", "BFA", "CRI", "MAR"]} | {"sea": scenarios.SEA}
    years_rows = []
    for area, members in areas.items():
        for year in range(2011, 2024):
            parts, recorded, present = [], 0.0, 0
            for iso in members:
                then = test.filter(pl.col("ISO") == iso, pl.col("year") == year)
                weather = train.filter(pl.col("ISO") == iso).sort("year")
                if then.is_empty() or weather.is_empty():
                    continue
                columns = {f: np.full(weather.height, then[f][0]) for f in curves.DAMAGE if f not in hazards}
                columns |= {f: weather[f].to_numpy() for f in hazards}
                parts.append((weather["year"].to_numpy(), damage(iso, columns)))
                recorded += float(then[tail.TARGET].fill_null(0)[0]) * 1000
                present += 1
            if present != len(members):
                continue  # a year without every member is not comparable
            levels = curves.country_levels(parts[0][1]) if len(parts) == 1 else curves.region_levels(parts)
            # The chance of any loss in the year; a region has one in practice every year.
            any_loss = float(parts[0][1]["p"].mean()) if len(parts) == 1 else 1.0
            for period in PERIODS:
                level = levels[f"once_in_{period}"]["predictive"] * 1000
                years_rows.append(
                    {
                        "area": area,
                        "year": year,
                        "period": period,
                        "level_usd2025": level,
                        "recorded_usd2025": recorded,
                        "exceeded": recorded > level,
                        # Where the level is 0, "exceeded" means any loss, whose chance is below 1/N.
                        "model_chance_of_exceeding": 1 / period if level > 0 else any_loss,
                    }
                )
        print(f"== {area} done", flush=True)
    detail = pl.DataFrame(years_rows)
    # Recorded losses by country and year are EM-DAT records: kept with the data, out of git.
    detail.write_csv(curves.climate_years.OUT / "backtest_years.csv", float_precision=1)
    rows = []
    for (area, period), mine in detail.group_by("area", "period", maintain_order=True):
        n, k = mine.height, int(mine["exceeded"].sum())
        p = 1 / period
        own = float(mine["model_chance_of_exceeding"].mean())
        rows.append(
            {
                "area": area,
                "once_in_years": period,
                "years_tested": n,
                "exceeded": k,
                "expected": n * p,
                "expected_by_model": float(mine["model_chance_of_exceeding"].sum()),
                "share": k / n,
                "expected_share": p,
                # Two-sided binomial test against the model's own mean chance, treating years as independent.
                "p_value": float(min(1.0, 2 * min(binom.cdf(k, n, own), binom.sf(k - 1, n, own)))),
                "zero_level_years": int((mine["level_usd2025"] == 0).sum()),
                "damage_candidate": candidate,
            }
        )
    table = pl.DataFrame(rows)
    table.write_csv(curves.RESULTS / "backtest.csv", float_precision=3)
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(12)
    print(table)


if __name__ == "__main__":
    main()
