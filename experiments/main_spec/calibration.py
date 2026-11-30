"""
Do the expected losses of the main specification match what was priced? (queue Q5)

All rows, 1981-2023: predicted yearly priced loss (chance times mean size, versions a and b) against the recorded total,
overall and without the largest recorded years; and the share of priced losses below given points of the size
distribution (a calibrated log-normal gives those shares).

Usage: ``pixi run python experiments/main_spec/calibration.py`` (after ``unpriced.py``)
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from scipy.special import expit
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from spec import IDATA, build_panel, load_experiment

from climate_risk.models.damage import MIN_MU, TARGET

unpriced = load_experiment("main_spec", "unpriced", "unpriced")


def main() -> None:
    panel = unpriced.flags(build_panel())
    observed = panel[TARGET].fill_null(0).to_numpy()
    priced = panel["priced"].to_numpy()
    with xr.open_datatree(IDATA / "damage_main.nc") as size:
        mu = np.maximum(np.logaddexp(0.0, unpriced.linear(size, panel, panel)), MIN_MU)[::4]
        sigma = unpriced.draws_of(size, "sigma")[::4][:, None]
    with xr.open_datatree(IDATA / "all_occurrence_b.nc") as occurrence:
        p_b = expit(unpriced.linear(occurrence, panel, panel))[::4]
    p_a = unpriced.constant_chance(int(priced.sum()), panel.height, len(mu))[:, None]
    mean = np.exp(mu + sigma**2 / 2)
    largest = np.sort(observed)[::-1]
    rows = []
    for version, p in (("a", p_a), ("b", p_b)):
        total = (p * mean).sum(axis=1)
        low, high = unpriced.interval(total)
        rows.append(
            {
                "version": version,
                "predicted_total_busd_median": float(np.median(total)) / 1e6,
                "lb": low / 1e6,
                "ub": high / 1e6,
                "recorded_total_busd": float(observed.sum()) / 1e6,
                "recorded_without_10_largest_busd": float(largest[10:].sum()) / 1e6,
            }
        )
    pl.DataFrame(rows).write_csv(unpriced.RESULTS / "calibration_totals.csv")
    z = (np.log(observed[priced]) - mu[:, priced]) / sigma
    below = norm.cdf(z).mean(axis=0)  # where each recorded loss falls in its own predicted distribution
    shares = [
        {"point": point, "share_of_recorded_losses_below": float((below < point).mean())}
        for point in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
    ]
    pl.DataFrame(shares).write_csv(unpriced.RESULTS / "calibration_sizes.csv")
    print(pl.DataFrame(rows), pl.DataFrame(shares), sep="\n")


if __name__ == "__main__":
    main()
