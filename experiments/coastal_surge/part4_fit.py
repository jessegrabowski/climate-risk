"""
Part 4/5: the two fits the scenario projections need besides counts and damage, for a surge variant.

``part4_fit.py <a|c> <occ|size>``: the loss-version-b occurrence model (chance of a priced loss) or the skewed,
size-dependent loss-size model, both on the full sample, with the settings of ``unpriced.py`` and ``size_tail.py``.
"""

import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part4_setup import setup

key, stage = sys.argv[1:3]
spec, term = setup(key)

import numpy as np

from run import SAMPLE_KWARGS
from spec import DAMAGE, IDATA, build_panel, load_experiment

from climate_risk.sample import sample_or_load

unpriced = load_experiment("main_spec", "unpriced", "unpriced")
panel = unpriced.flags(build_panel())
print(f"{key} {stage}: {panel.height} rows, features {DAMAGE}", flush=True)
if stage == "occ":
    rows, outcome = unpriced.occurrence_data(panel, "b")
    model = unpriced.occurrence_model(rows, outcome, panel)
    idata = sample_or_load(str(IDATA / "all_occurrence_b.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
    assert np.array_equal(idata["observed_data"]["occurred"].to_numpy(), outcome)
else:
    tail = load_experiment("main_spec", "size_tail", "size_tail")
    options = tail.MODELS["skewed_by_size"]
    model = tail.size_model(panel, **options)
    start = tail.SKEWED_START | {"spread_slope": -0.09}
    jittered = {v for v in model.free_RVs if v.name not in start}
    extra = {"tune": tail.SKEWED_TUNE, "compile_kwargs": {"jitter_rvs": jittered}}
    idata = sample_or_load(
        str(IDATA / "size_skewed_by_size_all.nc"),
        model=model,
        sample_kwargs={**SAMPLE_KWARGS, **tail.CAREFUL, **extra, "initvals": start},
    )
div = int(np.asarray(idata["sample_stats"]["diverging"].values).sum())
print(f"done {key} {stage}: divergences {div}", flush=True)
