"""
Task 7 Dec, step 1: the null-hazard check on the real code path of spec v3. Five simulated datasets (hazard slopes 0, as in
``experiments/recovery/run_null.py``) are fitted by the spec-v2 count model on the spec-v3 panel (``tc_rain_log`` standardised
within country). Pass: the mean estimate of the ``tc_rain_log`` slope is within half the mean posterior SD of 0.

Usage: ``pixi run python experiments/spec_v3/null_check.py <k> ...`` (k = 0..4), then ``... summary``.
"""

import sys

from pathlib import Path

import polars as pl
import pymc as pm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "recovery"))

import common
import design as d
import panel as p
import run_null
import spec_v2

from run import SAMPLE_KWARGS
from spec import TC_RAIN

JOBS = p.RESULTS / "jobs"


def run(k: int) -> None:
    done = JOBS / f"null_v3_{k}.csv"
    if done.exists():
        return
    truth, data = run_null.truth_and_data("null", k)
    v3 = p.build_panel_v3()
    assert (v3["ISO"] == data["ISO"]).all() and (v3["year"] == data["year"]).all()
    data = data.with_columns(v3[TC_RAIN])
    with spec_v2.counts_model(data, d.LINEAR):
        idata = pm.sample(progressbar=False, **SAMPLE_KWARGS)
    table = run_null.summarise(idata, truth, d.LINEAR, {"scenario": "null", "variant": "v3", "set": k})
    diagnostics = common.diagnostics(idata)
    JOBS.mkdir(parents=True, exist_ok=True)
    table.with_columns(
        pl.lit(diagnostics["divergences"]).alias("divergences"), pl.lit(diagnostics["max_r_hat"]).alias("max_r_hat")
    ).write_csv(done)
    print("done", k, diagnostics, flush=True)


def summary() -> None:
    rows = pl.concat([pl.read_csv(f) for f in sorted(JOBS.glob("null_v3_*.csv"))])
    out = []
    for parameter in [f"beta[{h}]" for h in d.HAZARDS]:
        mine = rows.filter(pl.col("parameter") == parameter)
        bias, half = float(mine["bias"].mean()), float(mine["sd"].mean()) / 2
        out.append(
            {
                "parameter": parameter,
                "datasets": mine.height,
                "mean_bias": bias,
                "half_mean_sd": half,
                "pass": abs(bias) <= half,
            }
        )
    table = pl.DataFrame(out)
    table.write_csv(p.RESULTS / "null_check_v3.csv", float_precision=4)
    print(table)
    print(rows.group_by("set").agg(pl.col("divergences").first(), pl.col("max_r_hat").first()).sort("set"))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        for k in sys.argv[1:]:
            run(int(k))
