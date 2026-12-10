"""
Task 7 Dec, step 1: spec-v3 fits against spec-v2 (PSIS-LOO difference with SE, parameters, divergences, r_hat).
v2 chance fit = the frozen ``all_occurrence_b.nc``. Adoption rule (fixed in the task): null check passes, 0 divergences,
r_hat <= 1.01, and LOO no worse than v2 by more than 2 SE.

Usage: ``pixi run python experiments/spec_v3/compare.py``
"""

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl
import xarray as xr

OUT = Path("results/2026-12-07-spec-v3")
PAIRS = {
    "count": (
        "data/idata/spec-v2/frequency_linear_all.nc",
        "data/idata/spec-v3/frequency_linear_all.nc",
        "hydrological_disasters",
    ),
    "size": (
        "data/idata/spec-v2/size_skewed_by_size_all.nc",
        "data/idata/spec-v3/size_skewed_by_size_all.nc",
        "ln_loss",
    ),
    "chance": ("data/idata/main_spec/all_occurrence_b.nc", "data/idata/spec-v3/all_occurrence_b.nc", "occurred"),
}
SCALARS = {
    "count": ["country_effect_loc", "country_effect_scale", "year_effect_sd", "psi", "alpha"],
    "size": ["country_effect_loc", "country_effect_scale", "year_effect_sd", "sigma", "spread_slope", "skew"],
    "chance": ["country_effect_loc", "country_effect_scale", "year_effect_sd"],
}


def main() -> None:
    rows, loo = [], []
    for kind, (v2, v3, observed) in PAIRS.items():
        pointwise = {}
        entry = {"model": kind}
        for label, path in (("v2", v2), ("v3", v3)):
            idata = xr.open_datatree(path)
            result = az.loo(idata, var_name=observed, pointwise=True)
            pointwise[label] = np.asarray(result.elpd_i)
            summary = az.summary(idata, var_names=[*SCALARS[kind], "beta"], kind="all", ci_prob=0.89)
            entry[f"divergences_{label}"] = int(np.asarray(idata["sample_stats"]["diverging"]).sum())
            entry[f"max_r_hat_{label}"] = float(summary["r_hat"].max())
            entry[f"pareto_k_gt_0.7_{label}"] = int((result.pareto_k > 0.7).sum())
            for name, row in summary.iterrows():
                rows.append(
                    {
                        "model": kind,
                        "fit": label,
                        "parameter": name,
                        "mean": float(row["mean"]),
                        "sd": float(row["sd"]),
                        "lb89": float(row["eti89_lb"]),
                        "ub89": float(row["eti89_ub"]),
                        "r_hat": float(row["r_hat"]),
                    }
                )
        diff = pointwise["v3"] - pointwise["v2"]
        entry |= {
            "elpd_v2": float(pointwise["v2"].sum()),
            "elpd_v3": float(pointwise["v3"].sum()),
            "diff_v3_minus_v2": float(diff.sum()),
            "se": float(np.sqrt(len(diff) * diff.var())),
        }
        loo.append(entry)
    pl.DataFrame(rows).write_csv(OUT / "spec_v3_parameters.csv", float_precision=4)
    table = pl.DataFrame(loo)
    table.write_csv(OUT / "spec_v3_loo.csv", float_precision=3)
    with pl.Config(tbl_rows=80, tbl_cols=14, tbl_width_chars=220):
        print(table)
        params = pl.DataFrame(rows).filter(~pl.col("parameter").str.contains("country_effect_loc|scale"))
        print(params.pivot(on="fit", index=["model", "parameter"], values=["mean", "sd"]))


if __name__ == "__main__":
    main()
