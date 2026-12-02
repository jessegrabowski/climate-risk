"""
Task 2 Dec c, step 1: prior predictive checks of spec v2.

v2 changes: size-model location prior N(12, 3) (``--tight`` instead applies the tighter set proposed on 2 Dec: location
N(12, 1.5), country scale Gamma(2, 2), slopes N(0, 0.5), sigma HalfNormal(0.5), spread slope N(0, 0.05)); count
dispersion alpha ~ Gamma(2, 0.1) (central 89%: 3.8 to 46). Rules, fixed by the task: every statistic's recorded value
inside the central 99% of its prior predictive; fewer than 5% of count draws above 10x the largest record; the recorded
share of country-years with a loss above GDP inside the central 99% of the prior predictive of that share.

Usage: ``pixi run python experiments/prior_predictive/prior_predictive_v2.py [--tight]``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prior_predictive as pp

RESULTS = Path("results/2026-12-02c-priors-baseline")
ALPHA_RATE = 0.1
LOCATION = {"loc_mu": 12.0, "loc_sd": 3.0}
TIGHT = pp.PROPOSALS["location_tight_spread"]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tight = "--tight" in sys.argv
    label = "v2_tight" if tight else "v2"
    table, info = pp.counts_stats({"alpha_rate": ALPHA_RATE})
    observed = info["observed"]
    recorded = {
        "share_zero": float((observed == 0).mean()),
        "median_count": float(np.median(observed)),
        "p99_count": float(np.quantile(observed, 0.99)),
        "any_above_10x_record": 0.0,
    }
    counts = pp.summarise(table, recorded, pp.fitted_slopes(info["design"]))
    counts.write_csv(RESULTS / f"prior_predictive_counts_{label}.csv", float_precision=5)
    print("COUNTS", counts.select("statistic", "prior_005", "prior_995", "recorded", "inside_central_99"), sep="\n")
    print("count draws above 10x record:", float(table["any_above_10x_record"].mean()))

    table, info = pp.damage_stats(TIGHT if tight else LOCATION, "prior")
    damage = pp.summarise(table, pp.recorded_damage(info))
    damage.write_csv(RESULTS / f"prior_predictive_damage_{label}.csv", float_precision=5)
    print("DAMAGE", damage.select("statistic", "prior_005", "prior_995", "recorded", "inside_central_99"), sep="\n")
    outside = damage.filter(~pl.col("inside_central_99"))["statistic"].to_list()
    print(label, "damage statistics outside central 99%:", outside or "none")


if __name__ == "__main__":
    main()
