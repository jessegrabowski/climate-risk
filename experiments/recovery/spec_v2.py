"""
Spec v2 (task 2 Dec c): the main specification with two prior changes.

    damage size   location of the country effects ~ Normal(12, 3) instead of Normal(0, 1)
    counts        dispersion alpha ~ Gamma(2, 0.1) instead of Gamma(2, 1)

Chance of a priced loss (version b) keeps its priors and its frozen fit. Same sampler settings as the main fits. Fits go to
``data/idata/spec-v2/``; the frozen fits and ``data/idata/main_spec`` are not touched.

Usage: ``pixi run python experiments/recovery/spec_v2.py counts|size``
"""

import sys

from pathlib import Path

import polars as pl
import pymc as pm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prior_predictive"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

import design as d

from model import build_hazard_model
from run import SAMPLE_KWARGS

FITS = Path("data/idata/spec-v2")
RECOVERY = Path("data/idata/recovery-v2")
ALPHA_RATE = 0.1
LOC_PRIOR = (12.0, 3.0)
tail = d.tail


def counts_model(panel: pl.DataFrame, features: list[str] | None = None) -> pm.Model:
    return build_hazard_model(panel, features or d.LINEAR, alpha_rate=ALPHA_RATE)


def size_model(panel: pl.DataFrame) -> pm.Model:
    return tail.size_model(panel, by_size=True, skewed=True, loc_prior=LOC_PRIOR)


def size_kwargs(model: pm.Model) -> dict:
    """Main sampler settings of the size model, with the hand-chosen start of the skewed fits."""
    start = tail.SKEWED_START | {"spread_slope": -0.09}
    return {
        **SAMPLE_KWARGS,
        **tail.CAREFUL,
        "tune": tail.SKEWED_TUNE,
        "initvals": start,
        "compile_kwargs": {"jitter_rvs": {v for v in model.free_RVs if v.name not in start}},
    }


def main() -> None:
    from climate_risk.sample import sample_or_load

    FITS.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1]
    if which == "counts":
        design, _ = d.counts_design()
        sample_or_load(
            str(FITS / "frequency_linear_all.nc"), model=counts_model(design.rows), sample_kwargs=SAMPLE_KWARGS
        )
    elif which == "size":
        design, _, _ = d.damage_design()
        model = size_model(design.rows)
        sample_or_load(str(FITS / "size_skewed_by_size_all.nc"), model=model, sample_kwargs=size_kwargs(model))
    else:
        raise SystemExit("counts or size")
    print("done", which)


if __name__ == "__main__":
    main()
