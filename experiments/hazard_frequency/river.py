"""
River discharge (GloFAS) in the frequency model: H4 of task 2026-11-24, queue item Q3 of 30 Nov.

Base = A0 (published covariates without co2, precipitation anomaly and rx5day z-scored within country, shared year
effect). Added, singly and together, both population-weighted over river pixels and z-scored within country:

    days   q_days_over_rp5_popmean   days with flow above the 1980-2025 5-year level
    max    q_annual_max_popmean      the year's largest daily flow

Counts: hydro (all hydrometeorological), flood (Flood + wet mass movement), storm, and geophysical as placebo.
All four specifications use the same rows, and each addition is compared with A0 by PSIS-LOO.

Usage: ``pixi run python experiments/hazard_frequency/river.py``
"""

import gc

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

from cyclones import panel_with_cyclones
from model import build_hazard_model, within_country_z
from run import BASE, COVARIATES, FITS, PRECIP, SAMPLE_KWARGS, interval

from climate_risk.models.frequency import TARGET
from climate_risk.models.identification import GEOPHYSICAL_COLUMN, _prepare
from climate_risk.sample import sample_or_load

RESULTS = Path("results/2026-11-30-river-discharge")
DAYS, PEAK = "q_days_over_rp5_popmean", "q_annual_max_popmean"
SPECS = {"A0": [], "days": [DAYS], "max": [PEAK], "both": [DAYS, PEAK]}
TARGETS = {
    "hydro": TARGET,
    "flood": "flood_disasters",
    "storm": "storm_disasters",
    "geophysical": GEOPHYSICAL_COLUMN,
}
# Earlier A0 fits on the 7,710 rows; reused only if no row is lost to missing river values.
SAVED_A0 = {
    "hydro": FITS / "H1.nc",
    "flood": FITS / "tc_flood_A0.nc",
    "storm": FITS / "tc_storm_A0.nc",
    "geophysical": FITS / "rob_A6_placebo_A0.nc",
}


def panel_with_rivers() -> tuple[pl.DataFrame, int]:
    """The A0 rows that also have both river variables, and the number of A0 rows before dropping any."""
    panel = panel_with_cyclones()
    river = pl.read_parquet(COVARIATES).select("ISO", pl.col("date").dt.date(), DAYS, PEAK)
    joined = panel.join(river, on=["ISO", "date"], how="left", maintain_order="left")
    assert joined.height == panel.height
    return within_country_z(joined, [DAYS, PEAK]).drop_nulls([DAYS, PEAK]), panel.height


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel, a0_rows = panel_with_rivers()
    correlations = panel.select(
        pl.corr("rx5day_popmean", DAYS).alias("rx5day_with_days"),
        pl.corr("rx5day_popmean", PEAK).alias("rx5day_with_max"),
        pl.corr(DAYS, PEAK).alias("days_with_max"),
        pl.corr("precip_anom_std_popmean", DAYS).alias("anomaly_with_days"),
    )
    correlations.with_columns(
        rows=pl.lit(panel.height),
        rows_dropped=pl.lit(a0_rows - panel.height),
        countries=pl.lit(panel["ISO"].n_unique()),
    ).write_csv(RESULTS / "rows_and_correlations.csv")
    print(f"{panel.height} rows ({a0_rows - panel.height} dropped)", correlations, flush=True)

    rows, loo_rows = [], []
    for counts, target in TARGETS.items():
        loos = {}
        for spec, added in SPECS.items():  # one fit in memory at a time
            columns = [*BASE, *PRECIP, *added]
            path = FITS / f"river_{counts}_{spec}.nc"
            if spec == "A0" and panel.height == a0_rows and SAVED_A0[counts].exists():
                path = SAVED_A0[counts]
            model = build_hazard_model(panel, columns, target=target)
            print(f"== {counts} {spec}", flush=True)
            idata = sample_or_load(str(path), model=model, sample_kwargs=SAMPLE_KWARGS)
            prepared = _prepare(panel, columns, [target])
            observed = idata["observed_data"][target].to_numpy()
            assert np.array_equal(observed, prepared[target].to_numpy()), f"{path} was fitted on other counts"
            loos[spec] = az.loo(idata, var_name=target, pointwise=True)
            summary = az.summary(idata, var_names=["beta", "psi", "alpha", "year_effect_sd"], kind="diagnostics")
            for term in columns:
                if term not in (*PRECIP, DAYS, PEAK):
                    continue
                draws = idata["posterior"]["beta"].sel(feature=term).to_numpy().ravel()
                low, high = interval(draws)
                rows.append(
                    {
                        "counts": counts,
                        "fit": spec,
                        "term": term,
                        "mean": float(draws.mean()),
                        "hdi89_lb": low,
                        "hdi89_ub": high,
                        "events": float(prepared[target].sum()),
                        "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                        "max_r_hat": float(summary["r_hat"].max()),
                    }
                )
            del idata, model
            gc.collect()
            pl.DataFrame(rows).write_csv(RESULTS / "coefficients.csv")
        for spec in ("days", "max", "both"):
            difference = np.asarray(loos[spec].elpd_i) - np.asarray(loos["A0"].elpd_i)
            loo_rows.append(
                {
                    "counts": counts,
                    "fit": spec,
                    "elpd_gain_over_A0": float(difference.sum()),
                    "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
                    "pareto_k_gt_0.7": int((loos[spec].pareto_k > 0.7).sum()),
                }
            )
        pl.DataFrame(loo_rows).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(12)
    print(pl.DataFrame(rows), pl.DataFrame(loo_rows), sep="\n", flush=True)


if __name__ == "__main__":
    main()
