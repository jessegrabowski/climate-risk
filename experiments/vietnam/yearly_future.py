"""Task 7 Dec b: the model's yearly loss distribution for every year 2024-2050 (SSP1, 2, 3, 5), for the continuous graph 1.

For a year Y: the observed 1981-2023 weather moved to Y's climate, population and income moved along the SSP, recording held at 2023.
The distribution pools posterior draws and the 40 weather years (so it has no single weather year's wiggle). Quantiles from one
simulated loss per draw and weather year; mean = the expected annual loss. Million 2025 US$.
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vnm_run as r

from vnm_run import ISO, curves

USD = 1e3 / 1e6  # thousand US$ -> million US$ per ... (values are thousand US$; /1000 gives million)


def simulate(parts: dict, rng: np.random.Generator) -> np.ndarray:
    p, mu, spread, alpha = parts["p"], parts["mu"], parts["spread"], parts["alpha"]
    alpha = np.broadcast_to(alpha, mu.shape)
    delta = alpha / np.sqrt(1 + alpha**2)
    z = delta * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(mu.shape)
    return (rng.random(mu.shape) < p) * np.exp(mu + spread * z) / 1000


def main() -> None:
    c = r.VnmCurves([ISO], spec="v2")
    rng = np.random.default_rng(11)
    rows = []
    for year in [None, *range(2024, 2051)]:
        for ssp in (1, 2, 3, 5) if year else (None,):
            parts = c.damage(ISO, c.columns(year, ssp))
            sims = simulate(parts, rng).ravel()
            expected = float((parts["p"] * curves.tail.expected_size(parts)).mean() / 1000)
            q = np.quantile(sims, [0.05, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95])
            rows.append(
                {
                    "year": year or 2023,
                    "ssp": ssp or 0,
                    "mean": expected,
                    "p05": q[0],
                    "p125": q[1],
                    "p25": q[2],
                    "median": q[3],
                    "p75": q[4],
                    "p875": q[5],
                    "p95": q[6],
                }
            )
            print(rows[-1], flush=True)
    pl.DataFrame(rows).write_csv(r.OUT / "yearly-future.csv", float_precision=2)


if __name__ == "__main__":
    main()
