"""
``draw_priors.py`` against PyMC's own prior draws of the real models: location, spread and range of the parameters must
agree. Usage: ``pixi run python experiments/prior_predictive/checks.py``
"""

import sys

from pathlib import Path

import numpy as np
import polars as pl
import pymc as pm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

import design as d
import draw_priors as pr

from model import build_hazard_model

N = 2000


def compare(name: str, mine: np.ndarray, theirs: np.ndarray) -> bool:
    a, b = np.quantile(mine, [0.05, 0.5, 0.95]), np.quantile(theirs, [0.05, 0.5, 0.95])
    spread = max(abs(b[2] - b[0]), 1e-9)
    ok = bool(np.all(np.abs(a - b) < 0.12 * spread))
    print(f"{name:24s} mine {np.round(a, 3)} pymc {np.round(b, 3)} {'ok' if ok else 'DIFFERENT'}")
    return ok


def main() -> None:
    design, _ = d.counts_design()
    with build_hazard_model(design.rows, d.LINEAR):
        theirs = pm.sample_prior_predictive(
            draws=N,
            random_seed=1,
            var_names=[
                "beta",
                "country_effect_loc",
                "country_effect_scale",
                "year_effect_sd",
                "psi",
                "alpha",
                "year_effect",
            ],
        ).prior
    mine = pr.counts_prior(np.random.default_rng(2), N, design)
    ok = [
        compare("counts beta[0]", mine["beta"][:, 0], theirs["beta"].values[0, :, 0]),
        compare("counts effect loc", mine["country_effect_loc"], theirs["country_effect_loc"].values[0]),
        compare("counts effect scale", mine["country_effect_scale"], theirs["country_effect_scale"].values[0]),
        compare("counts year sd", mine["year_effect_sd"], theirs["year_effect_sd"].values[0]),
        compare("counts psi", mine["psi"], theirs["psi"].values[0]),
        compare("counts alpha", mine["alpha"], theirs["alpha"].values[0]),
        compare("counts year effect last", mine["year_effect"][:, -1], theirs["year_effect"].values[0][:, -1]),
    ]
    sdesign, _, _ = d.damage_design()
    rows = sdesign.rows.filter(pl.col("priced"))
    with d.tail.size_model(sdesign.rows, by_size=True, skewed=True):
        theirs = pm.sample_prior_predictive(
            draws=N, random_seed=1, var_names=["sigma", "spread_slope", "skew", "beta", "year_effect_sd"]
        ).prior
    mine = pr.size_prior(np.random.default_rng(3), N, sdesign)
    ok += [
        compare("size sigma", mine["sigma"], theirs["sigma"].values[0]),
        compare("size spread slope", mine["spread_slope"], theirs["spread_slope"].values[0]),
        compare("size skew", mine["skew"], theirs["skew"].values[0]),
        compare("size beta[0]", mine["beta"][:, 0], theirs["beta"].values[0, :, 0]),
        compare("size year sd", mine["year_effect_sd"], theirs["year_effect_sd"].values[0]),
    ]
    print("all agree" if all(ok) else "SOME DIFFER", rows.height, "priced rows")
    assert all(ok)


if __name__ == "__main__":
    main()
