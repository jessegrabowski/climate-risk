"""
Fit the main specification and its comparisons on one set of rows (queue Q4).

Frequency (hydro counts): published (stage 2, with co2), A0 (reused from Q3), main, main without storm rain; and the
geophysical placebo with A0 (reused) and main. Damage: D0 published, A0 (year effect + precipitation anomaly + rx5day),
main, main without storm rain. Each comparison is by PSIS-LOO on identical rows.

Usage: ``pixi run python experiments/main_spec/fits.py``
"""

import gc
import sys

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

from model import build_hazard_model
from run import BASE, FITS, PRECIP, SAMPLE_KWARGS, interval
from spec import (
    ANOMALY,
    DAMAGE,
    DAMAGE_CONTROLS,
    FREQUENCY,
    IDATA,
    RAIN,
    RESULTS,
    TC_RAIN,
    build_panel,
    load_experiment,
)

from climate_risk.models.damage import FEATURES as PUBLISHED_DAMAGE
from climate_risk.models.damage import TARGET as DAMAGE_TARGET
from climate_risk.models.frequency import TARGET, build_hierarchical_frequency_model
from climate_risk.models.identification import GEOPHYSICAL_COLUMN
from climate_risk.sample import sample_or_load

damage = load_experiment("damage_hazard", "fit", "damage_fit")
# The main damage fit had 16 divergences at the usual target; it is sampled with smaller steps.
CAREFUL = {"damage_main": {"target_accept": 0.99}}


def fit(name: str, model, target: str, path, observed: np.ndarray | None, slopes: list, models: list):
    """Sample (or load), record slopes and diagnostics, and return pointwise LOO and the observed values."""
    print(f"== {name}", flush=True)
    idata = sample_or_load(str(path), model=model, sample_kwargs={**SAMPLE_KWARGS, **CAREFUL.get(name, {})})
    seen = np.asarray(idata["observed_data"][target].to_numpy())
    if observed is not None:
        assert np.array_equal(seen, observed), f"{name} is on other rows"
    loo = az.loo(idata, var_name=target, pointwise=True)
    free = [v.name for v in model.free_RVs]
    diagnostics = az.summary(idata, var_names=free, kind="diagnostics")
    models.append(
        {
            "model": name,
            "rows": len(seen),
            "total": float(seen.sum()),
            "elpd": float(loo.elpd),
            "pareto_k_gt_0.7": int((loo.pareto_k > 0.7).sum()),
            "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
            "max_r_hat": float(diagnostics["r_hat"].max()),
            "min_ess_bulk": float(diagnostics["ess_bulk"].min()),
        }
    )
    posterior = idata["posterior"]
    for term in posterior["feature"].to_numpy():
        draws = posterior["beta"].sel(feature=term).to_numpy().ravel()
        low, high = interval(draws)
        slopes.append({"model": name, "term": str(term), "mean": float(draws.mean()), "lb": low, "ub": high})
    elpd = np.asarray(loo.elpd_i)
    del idata, model, posterior
    gc.collect()
    pl.DataFrame(models).write_csv(RESULTS / "models.csv")
    pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")
    return elpd, seen


def compare(loos: dict, pairs: list[tuple[str, str]]) -> list[dict]:
    out = []
    for first, second in pairs:
        difference = loos[first] - loos[second]
        out.append(
            {
                "model": first,
                "against": second,
                "elpd_difference": float(difference.sum()),
                "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
            }
        )
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    IDATA.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    without = [f for f in FREQUENCY if f != TC_RAIN]
    print(f"{panel.height} rows, {panel['ISO'].n_unique()} countries", flush=True)
    panel.select(
        pl.corr(RAIN, TC_RAIN).alias("rx5day_with_storm_rain"),
        pl.corr("tc_share_34kt", TC_RAIN).alias("cyclone_share_with_storm_rain"),
        pl.corr("q_annual_max_popmean", TC_RAIN).alias("flow_with_storm_rain"),
        (pl.col(TC_RAIN) > 0).sum().alias("rows_with_storm_rain"),
        rows=pl.len(),
    ).write_csv(RESULTS / "rows.csv")

    slopes, models, loos = [], [], {}
    counts = None
    for name, build, path in (
        ("published", lambda: build_hierarchical_frequency_model(panel), IDATA / "frequency_published.nc"),
        ("A0", lambda: build_hazard_model(panel, [*BASE, *PRECIP]), FITS / "river_hydro_A0.nc"),
        ("main", lambda: build_hazard_model(panel, FREQUENCY), IDATA / "frequency_main.nc"),
        ("main_no_storm_rain", lambda: build_hazard_model(panel, without), IDATA / "frequency_no_storm_rain.nc"),
    ):
        loos[name], counts = fit(name, build(), TARGET, path, counts, slopes, models)
    placebo_counts = None
    for name, features, path in (
        ("placebo_A0", [*BASE, *PRECIP], FITS / "river_geophysical_A0.nc"),
        ("placebo_main", FREQUENCY, IDATA / "frequency_placebo_main.nc"),
    ):
        model = build_hazard_model(panel, features, target=GEOPHYSICAL_COLUMN)
        loos[name], placebo_counts = fit(name, model, GEOPHYSICAL_COLUMN, path, placebo_counts, slopes, models)

    losses = None
    a0 = [*DAMAGE_CONTROLS, ANOMALY, RAIN]
    for name, features, year_effect in (
        ("damage_published", list(PUBLISHED_DAMAGE), False),
        ("damage_A0", a0, True),
        ("damage_main", DAMAGE, True),
        ("damage_main_no_storm_rain", [f for f in DAMAGE if f != TC_RAIN], True),
    ):
        assert panel.drop_nulls(features).height == panel.height, f"{name} would drop rows"
        model = damage.build_model(panel, features, year_effect=year_effect)
        loos[name], losses = fit(name, model, DAMAGE_TARGET, IDATA / f"{name}.nc", losses, slopes, models)

    comparisons = compare(
        loos,
        [
            ("A0", "published"),
            ("main", "published"),
            ("main", "A0"),
            ("main", "main_no_storm_rain"),
            ("placebo_main", "placebo_A0"),
            ("damage_A0", "damage_published"),
            ("damage_main", "damage_published"),
            ("damage_main", "damage_A0"),
            ("damage_main", "damage_main_no_storm_rain"),
        ],
    )
    pl.DataFrame(comparisons).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(12)
    print(pl.DataFrame(slopes), pl.DataFrame(models), pl.DataFrame(comparisons), sep="\n", flush=True)


if __name__ == "__main__":
    main()
