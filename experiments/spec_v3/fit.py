"""
Task 7 Dec, step 1: the spec-v3 fits on the real data (counts, damage size, chance of a priced loss), saved to
``data/idata/spec-v3/``. Spec v3 = spec v2 (priors of 2 Dec c) with ``tc_rain_log`` standardised within country. The chance fit is
refitted too (v2 reused the frozen one), because its ``tc_rain_log`` column changes meaning.

Usage: ``pixi run python experiments/spec_v3/fit.py counts|size|chance``
"""

import sys

from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "recovery"))
sys.path.insert(0, str(HERE.parent / "prior_predictive"))

import design as d
import panel as p
import spec_v2

from run import SAMPLE_KWARGS

from climate_risk.sample import sample_or_load


def main() -> None:
    p.FITS.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1]
    panel = d.unpriced.flags(p.build_panel_v3())
    if which == "counts":
        design, _ = d.counts_design(panel)
        sample_or_load(
            str(p.FITS / "frequency_linear_all.nc"),
            model=spec_v2.counts_model(design.rows),
            sample_kwargs=SAMPLE_KWARGS,
        )
    elif which == "size":
        design, _, _ = d.damage_design(panel)
        model = spec_v2.size_model(design.rows)
        sample_or_load(
            str(p.FITS / "size_skewed_by_size_all.nc"), model=model, sample_kwargs=spec_v2.size_kwargs(model)
        )
    elif which == "chance":
        rows, outcome = d.unpriced.occurrence_data(panel, "b")
        model = d.unpriced.occurrence_model(rows, outcome, panel)
        sample_or_load(str(p.FITS / "all_occurrence_b.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
    else:
        raise SystemExit("counts, size or chance")
    print("done", which)


if __name__ == "__main__":
    main()
