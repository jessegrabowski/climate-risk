"""
Task 7 Dec, step 2: recorded priced-loss totals against simulated totals, on the main spec (spec v2 size model, frozen chance fit;
v3 was not adopted).

For each area and window (2014-23 and 1981-2023): 4,000 simulated histories, one per posterior draw (chance and size draws paired by
index, spread evenly over the chains), each country-year using its own observed covariates and its own year effect. A priced loss
occurs with the chance of that row and has the skew-normal size of that row; the counts model does not enter the dollar totals.
Reported: the percentile of the recorded total in the simulated totals (pass: 5th to 95th), the expected annual loss (mean of the
simulated 2014-23 totals / 10), the median simulated 10-year mean, the recorded 2014-23 mean, and the two ratios.

Usage: ``pixi run python experiments/record_check/run.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recovery"))

import levels
import run_level

OUT = Path("results/2026-12-07-record-check")
SIZE = Path("data/idata/spec-v2/size_skewed_by_size_all.nc")
CHANCE = Path("data/idata/main_spec/all_occurrence_b.nc")
WINDOWS = {"2014-23": (2014, 2023), "1981-2023": (1981, 2023)}
HISTORIES = 4000
SEED = 20261207


def simulate_totals(parts: dict, rng: np.random.Generator) -> np.ndarray:
    """Simulated total loss (thousand US$) per draw for rows given draws x rows parameters."""
    p, mu, spread, alpha = parts["p"], parts["mu"], parts["spread"], parts["alpha"]
    delta = alpha / np.sqrt(1 + alpha**2)
    z = delta * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(mu.shape)
    priced = rng.random(mu.shape) < p
    return (priced * np.exp(mu + spread * z)).sum(axis=1)


def percentile(simulated: np.ndarray, recorded: float) -> float:
    return float(100 * ((simulated < recorded).mean() + 0.5 * (simulated == recorded).mean()))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    design, recorded, _ = levels.d.damage_design()
    size = levels.draws_from(run_level.posterior_of(SIZE), design, levels.SIZE_SCALARS, HISTORIES)
    chance = levels.draws_from(run_level.posterior_of(CHANCE), design, (), HISTORIES)
    year, iso = design.rows["year"].to_numpy(), design.rows["ISO"].to_numpy()
    rng = np.random.default_rng(SEED)
    out, drawn = [], {}
    for area, members in levels.AREAS.items():
        present = [m for m in members if m in set(design.isos)]
        row = {
            "area": area,
            "members_present": " ".join(present),
            "members_missing": " ".join(set(members) - set(present)),
        }
        for window, (first, last) in WINDOWS.items():
            rows = np.flatnonzero(np.isin(iso, present) & (year >= first) & (year <= last))
            parts = levels.damage_parts(size, chance, design, rows, held=False)
            total = simulate_totals(parts, rng) / 1000  # million US$
            actual = recorded[rows].sum() / 1000
            drawn[(area, window)] = total
            low, middle, high = np.quantile(total, [0.05, 0.5, 0.95])
            years = last - first + 1
            row |= {
                f"recorded_total_{window}": actual,
                f"sim_p05_{window}": low,
                f"sim_median_{window}": middle,
                f"sim_p95_{window}": high,
                f"sim_mean_{window}": total.mean(),
                f"percentile_{window}": percentile(total, actual),
                f"pass_{window}": bool(low <= actual <= high),
                f"tail_{window}": "ok" if low <= actual <= high else "record low" if actual < low else "record high",
                f"eal_{window}_musd_per_year": total.mean() / years,
                f"median_mean_{window}_musd_per_year": middle / years,
                f"recorded_mean_{window}_musd_per_year": actual / years,
            }
        for window, years in (("2014-23", 10), ("1981-2023", 43)):
            row[f"eal_over_record_{window}"] = (
                row[f"eal_{window}_musd_per_year"] / row[f"recorded_mean_{window}_musd_per_year"]
            )
            row[f"median_over_record_{window}"] = (
                row[f"median_mean_{window}_musd_per_year"] / row[f"recorded_mean_{window}_musd_per_year"]
            )
        row["consistent_with_record"] = row["pass_2014-23"] and row["pass_1981-2023"]
        out.append(row)
        print(
            "==",
            area,
            {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in row.items()
                if "percentile" in k or "over_record" in k or k.startswith("pass")
            },
            flush=True,
        )
    table = pl.DataFrame(out)
    table.write_csv(OUT / "record-check-2026-12-07.csv", float_precision=4)
    np.savez_compressed(OUT / "simulated_totals.npz", **{f"{a}_{w}": v for (a, w), v in drawn.items()})
    print(
        table.select(
            "area",
            "percentile_2014-23",
            "tail_2014-23",
            "percentile_1981-2023",
            "tail_1981-2023",
            "eal_over_record_2014-23",
            "median_over_record_2014-23",
            "consistent_with_record",
        )
    )


if __name__ == "__main__":
    main()
