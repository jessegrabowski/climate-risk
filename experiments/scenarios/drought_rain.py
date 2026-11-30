"""
The drought occurrence model with the rain indices only, for projections (queue Q6).

The 28d model has soil moisture as well, which has no projection here, and its measures move together, so shifting the
rain indices alone in it would not be meaningful. This is the same model with lowest SPI-3, lowest SPI-12 and last
year's lowest SPI-12 (population-weighted), on the same rows, compared by PSIS-LOO with no hazard terms.

Usage: ``pixi run python experiments/scenarios/drought_rain.py``
"""

import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))

from spec import load_experiment

from climate_risk.sample import sample_or_load

drought = load_experiment("drought", "model", "drought_model")
FEATURES = ["spi3_min_popmean", "spi12_min_popmean", "spi12_min_lag_popmean"]
FIT = drought.FITS / "drought_rain_only.nc"
RESULTS = Path("results/2026-11-30-scenarios")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel, _ = drought.build_panel()
    loos, rows = {}, []
    for name, features, path in (
        ("rain_only", FEATURES, FIT),
        ("no_hazards", [], drought.FITS / "drought_none.nc"),
    ):
        model = drought.build_model(panel, "drought", features)
        idata = sample_or_load(str(path), model=model, sample_kwargs=drought.SAMPLE_KWARGS)
        assert np.array_equal(idata["observed_data"]["y"].to_numpy(), panel["drought"].to_numpy())
        loos[name] = az.loo(idata, var_name="y", pointwise=True)
        diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
        row = {
            "model": name,
            "rows": panel.height,
            "drought_years": int(panel["drought"].sum()),
            "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
            "max_r_hat": float(diagnostics["r_hat"].max()),
        }
        for feature in features:
            draws = idata["posterior"]["beta"].sel(feature=feature).to_numpy().ravel()
            row[f"{feature} slope"] = float(draws.mean())
            row[f"{feature} lb"], row[f"{feature} ub"] = drought.interval(draws)
        rows.append(row)
        del idata, model
    difference = np.asarray(loos["rain_only"].elpd_i) - np.asarray(loos["no_hazards"].elpd_i)
    rows[0]["gain_over_no_hazards"] = float(difference.sum())
    rows[0]["dse"] = float(np.sqrt(difference.size * difference.var(ddof=1)))
    pl.DataFrame(rows).write_csv(RESULTS / "drought_model.csv")
    pl.Config.set_tbl_cols(20)
    print(pl.DataFrame(rows), flush=True)


if __name__ == "__main__":
    main()
