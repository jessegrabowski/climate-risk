"""
Part B's count ratios under the count model with ln GDP per capita linear (task 1 Dec b, step 2).

Usage: ``pixi run python experiments/fiscal/counts_linear.py``
"""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scenarios"))

import economy

if __name__ == "__main__":
    economy.main(
        count_fit=Path("data/idata/fiscal/frequency_linear_all.nc"),
        out=Path("results/2026-12-01b-fiscal-curves/count_ratios_linear.csv"),
    )
