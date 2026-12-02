"""
Task 2 Dec c, step 1: the spec-v2 fits on the real data against the frozen ones: PSIS-LOO difference (with its SE), hazard
slopes, the size model's location, sigma, spread slope and skew, divergences and r_hat.

Counts are compared with the linear-income count fit of 1 Dec (``data/idata/fiscal``), the size model with the frozen
skewed, size-dependent fit. Usage: ``pixi run python experiments/recovery/compare_v2.py``
"""

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl
import xarray as xr

OUT = Path("results/2026-12-02c-priors-baseline")
PAIRS = {
    "count": (
        "data/idata/fiscal/frequency_linear_all.nc",
        "data/idata/spec-v2/frequency_linear_all.nc",
        "hydrological_disasters",
    ),
    "size": (
        "data/idata/main_spec/size_skewed_by_size_all.nc",
        "data/idata/spec-v2/size_skewed_by_size_all.nc",
        "ln_loss",
    ),
}
SCALARS = {
    "count": ["country_effect_loc", "country_effect_scale", "year_effect_sd", "psi", "alpha"],
    "size": ["country_effect_loc", "country_effect_scale", "year_effect_sd", "sigma", "spread_slope", "skew"],
}


def loo_pointwise(path: str, name: str) -> tuple[np.ndarray, float]:
    idata = xr.open_datatree(path)
    result = az.loo(idata, var_name=name, pointwise=True)
    return np.asarray(result.elpd_i), int((result.pareto_k > 0.7).sum())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, loo = [], []
    for kind, (frozen, new, observed) in PAIRS.items():
        a, bad_a = loo_pointwise(frozen, observed)
        b, bad_b = loo_pointwise(new, observed)
        diff = b - a
        loo.append(
            {
                "model": kind,
                "elpd_frozen": float(a.sum()),
                "elpd_v2": float(b.sum()),
                "elpd_diff_v2_minus_frozen": float(diff.sum()),
                "se": float(np.sqrt(len(diff) * diff.var())),
                "pareto_k_gt_0.7_frozen": bad_a,
                "pareto_k_gt_0.7_v2": bad_b,
            }
        )
        for label, path in (("frozen", frozen), ("v2", new)):
            idata = xr.open_datatree(path)
            post = idata["posterior"].to_dataset()
            names = [v.name if hasattr(v, "name") else v for v in SCALARS[kind]] + ["beta"]
            summary = az.summary(idata, var_names=names, kind="all", ci_prob=0.89)
            for name, row in summary.iterrows():
                rows.append(
                    {
                        "model": kind,
                        "fit": label,
                        "parameter": name,
                        "mean": float(row["mean"]),
                        "sd": float(row["sd"]),
                        "hdi_5.5": float(row["eti89_lb"]),
                        "hdi_94.5": float(row["eti89_ub"]),
                        "r_hat": float(row["r_hat"]),
                    }
                )
            stats = np.asarray(post.sizes["chain"])  # keep the import used
            loo[-1][f"divergences_{label}"] = int(np.asarray(idata["sample_stats"]["diverging"]).sum())
            loo[-1][f"max_r_hat_{label}"] = float(
                max(r["r_hat"] for r in rows if r["model"] == kind and r["fit"] == label)
            )
            del stats
    pl.DataFrame(rows).write_csv(OUT / "spec_v2_parameters.csv", float_precision=4)
    pl.DataFrame(loo).write_csv(OUT / "spec_v2_loo.csv", float_precision=3)
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=200):
        print(pl.DataFrame(loo))
        table = pl.DataFrame(rows).pivot(on="fit", index=["model", "parameter"], values=["mean", "sd"])
        print(table)


if __name__ == "__main__":
    main()
