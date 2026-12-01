"""
The new fits of task 1 Dec b (steps 2 and 3). Saved to ``data/idata/fiscal/``; the frozen fits are not touched.

Step 2, count model with ln GDP per capita linear (no square), on all rows and on 1990-2010.
Step 3, damage candidates (all with chance version b and the skewed, size-dependent size model):

    i    as frozen: fitted on 1981-2023                                  (saved fits, nothing new)
    ii   the same fitted on 1990-2023
    iii  ii plus a country-level term in ln(spread), prior sd HalfNormal(0.3)

Candidates i and ii share their 1990-2010 fits for the held-out test; iii needs its own size fit there.

Usage: ``pixi run python experiments/fiscal/fits.py``
"""

import gc
import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from model import build_hazard_model
from run import SAMPLE_KWARGS
from spec import FREQUENCY, build_panel, load_experiment

from climate_risk.models.frequency import TARGET as COUNTS
from climate_risk.sample import sample_or_load

tail = load_experiment("main_spec", "size_tail", "size_tail")
unpriced = tail.unpriced
FITS = Path("data/idata/fiscal")
RESULTS = Path("results/2026-12-01b-fiscal-curves")
SQUARE = "square_ln_gdp_pc"
LINEAR = [f for f in FREQUENCY if f != SQUARE]
FIRST_RECENT = 1990
SIZE = {"by_size": True, "skewed": True}


def fit(name: str, model, observed_name: str, observed: np.ndarray, report: list, **kwargs) -> None:
    """Sample (or load) one model and record its diagnostics; one fit in memory at a time."""
    print(f"== {name}", flush=True)
    path = FITS / f"{name}.nc"
    idata = sample_or_load(str(path), model=model, sample_kwargs={**SAMPLE_KWARGS, **kwargs})
    assert np.allclose(idata["observed_data"][observed_name].to_numpy(), observed), f"{name} is on other rows"
    diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
    report.append(
        {
            "fit": name,
            "rows": len(observed),
            "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
            "max_r_hat": float(diagnostics["r_hat"].max()),
            "min_ess_bulk": float(diagnostics["ess_bulk"].min()),
        }
    )
    pl.DataFrame(report).write_csv(RESULTS / "fit_diagnostics.csv")
    print(report[-1], flush=True)
    del idata
    gc.collect()


def main() -> None:
    FITS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = unpriced.flags(build_panel())
    train, _, _ = unpriced.split_of.split()
    train = unpriced.flags(train)
    recent = panel.filter(pl.col("year") >= FIRST_RECENT)
    report: list[dict] = []

    for name, rows in (("frequency_linear_all", panel), ("frequency_linear_train", train)):
        counts = rows[COUNTS].fill_null(0).to_numpy()
        fit(name, build_hazard_model(rows, LINEAR), COUNTS, counts, report)

    rows, outcome = unpriced.occurrence_data(recent, "b")
    fit("occurrence_b_1990", unpriced.occurrence_model(rows, outcome, recent), "occurred", outcome, report)

    careful = {**tail.CAREFUL, "tune": tail.SKEWED_TUNE, "initvals": tail.SKEWED_START | {"spread_slope": -0.09}}
    for name, rows, country_spread in (
        ("size_ii_all", recent, False),
        ("size_iii_all", recent, True),
        ("size_iii_train", train, True),
    ):
        model = tail.size_model(rows, country_spread=country_spread, **SIZE)
        jittered = {v for v in model.free_RVs if v.name not in careful["initvals"]}
        losses = np.log(rows.filter(pl.col("priced"))[tail.TARGET].to_numpy())
        fit(name, model, "ln_loss", losses, report, **careful, compile_kwargs={"jitter_rvs": jittered})


if __name__ == "__main__":
    main()
