"""
Why is the rainfall placebo negative? (task 2026-11-27, part 1)

The country-level placebo (A0 set-up: published covariates without co2, precipitation anomaly and rx5day z-scored
within country, shared year effect) on three versions of the geophysical count:

    all          earthquakes + volcanic activity + dry mass movements   (the 24 November fit, reused)
    no_dry       earthquakes + volcanic activity
    earthquake   earthquakes only

Each is compared by PSIS-LOO with the same fit without rx5day. Also describes the dry mass movements: how many per year
and how they line up with rx5day. The hypothesis tested is that in wet years a mass movement gets recorded as wet
(hydro) rather than dry (geophysical).

Usage: ``pixi run python experiments/hazard_frequency/placebo.py``
"""

import gc

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

from model import build_hazard_model
from robustness import PRECIP_ONLY, RX, build_panel
from run import BASE, CACHE, FITS, SAMPLE_KWARGS, interval

from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.models.identification import GEOPHYSICAL_COLUMN, _prepare, recount_events
from climate_risk.sample import sample_or_load

RESULTS = Path("results/2026-11-27-placebo")
VARIANTS = {
    "all": ("Earthquake", "Volcanic activity", "Mass movement (dry)"),
    "no_dry": ("Earthquake", "Volcanic activity"),
    "earthquake": ("Earthquake",),
}
DESCRIBE = {"dry": ("Mass movement (dry)",), "wet": ("Mass movement (wet)",)}


def panel_with_counts() -> pl.DataFrame:
    """The robustness rows with one count column per variant and per mass-movement type."""
    complete = [*PRECIP_ONLY, RX, "rx5day_detrended", "rx5day_lead", "rx5day_mean", "rx5day_max"]
    with_covariates = [feature for feature in BASE if feature != "ln_population"] + ["population"]
    panel = build_panel().drop_nulls([*complete, *with_covariates])  # the rows of the 24 November placebo
    events = load_emdat_events(CACHE)
    for name, types in {**VARIANTS, **DESCRIBE}.items():
        panel = recount_events(panel, events, types, column=f"count_{name}")
    return panel


def describe_dry(panel: pl.DataFrame) -> None:
    """Dry mass movements by year, and their relation to rx5day in the panel's rows."""
    prepared = _prepare(panel, [*BASE, *PRECIP_ONLY, RX], ["count_dry", "count_wet"])
    z = panel.select("ISO", "date", RX)
    table = pl.from_pandas(prepared[["ISO", "date", "count_dry", "count_wet"]]).with_columns(pl.col("date").dt.date())
    table = table.join(z, on=["ISO", "date"], how="left")
    assert table.height == len(prepared) and table[RX].null_count() == 0
    yearly = (
        table.group_by(pl.col("date").dt.year().alias("year"))
        .agg(pl.col("count_dry").sum(), pl.col("count_wet").sum(), pl.col(RX).mean().alias("mean_rx5day_z"))
        .sort("year")
    )
    yearly.write_csv(RESULTS / "mass_movements_by_year.csv")

    rows = []
    rng = np.random.default_rng(1)
    for name in DESCRIBE:
        counts, rain = table[f"count_{name}"].to_numpy(), table[RX].to_numpy()
        ever = table.filter(pl.col(f"count_{name}").sum().over("ISO") > 0)
        wet_years = counts > 0
        # Bootstrap over countries for the mean rx5day z of the country-years that had such an event.
        with_event = table.filter(pl.col(f"count_{name}") > 0).group_by("ISO").agg(pl.col(RX).sum(), pl.len())
        sums, sizes = with_event[RX].to_numpy(), with_event["len"].to_numpy()
        picks = rng.integers(0, len(sums), size=(10000, len(sums)))
        means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
        low, high = np.quantile(means, [0.055, 0.945])
        rows.append(
            {
                "type": name,
                "events": float(counts.sum()),
                "country_years_with_event": int(wet_years.sum()),
                "countries": with_event.height,
                "mean_events_per_year": float(yearly[f"count_{name}"].mean()),
                "corr_country_year_all_rows": float(np.corrcoef(counts, rain)[0, 1]),
                "corr_country_year_countries_with_any": float(
                    np.corrcoef(ever[f"count_{name}"].to_numpy(), ever[RX].to_numpy())[0, 1]
                ),
                "corr_yearly_totals": float(np.corrcoef(yearly[f"count_{name}"], yearly["mean_rx5day_z"])[0, 1]),
                "mean_rx5day_z_when_event": float(rain[wet_years].mean()),
                "p5.5": float(low),
                "p94.5": float(high),
            }
        )
    pl.DataFrame(rows).write_csv(RESULTS / "mass_movements.csv")
    pl.Config.set_tbl_cols(12)
    print(pl.DataFrame(rows), flush=True)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = panel_with_counts()
    assert panel.height == 7710
    reference = panel[GEOPHYSICAL_COLUMN].fill_null(0).to_numpy()
    assert np.array_equal(panel["count_all"].fill_null(0).to_numpy(), reference)
    describe_dry(panel)

    rows = []
    for name in VARIANTS:
        target = GEOPHYSICAL_COLUMN if name == "all" else f"count_{name}"
        loos = {}
        for label, features in (("base", [*BASE, *PRECIP_ONLY]), ("rx5day", [*BASE, *PRECIP_ONLY, RX])):
            if name == "all":
                path = FITS / ("rob_base_placebo.nc" if label == "base" else "rob_A6_placebo_A0.nc")
            else:
                path = FITS / f"placebo_{name}_{label}.nc"
            model = build_hazard_model(panel, features, target=target)
            print(f"== {name} {label}", flush=True)
            idata = sample_or_load(str(path), model=model, sample_kwargs=SAMPLE_KWARGS)
            prepared = _prepare(panel, features, [target])
            observed = idata["observed_data"][target].to_numpy()
            assert np.array_equal(observed, prepared[target].to_numpy()), f"{path} was fitted on other counts"
            loos[label] = az.loo(idata, var_name=target, pointwise=True)
            if label == "rx5day":
                draws = idata["posterior"]["beta"].sel(feature=RX).to_numpy().ravel()
                low, high = interval(draws)
                summary = az.summary(idata, var_names=["beta", "psi", "alpha"], kind="diagnostics")
                row = {
                    "counts": name,
                    "events": float(prepared[target].sum()),
                    "slope": float(draws.mean()),
                    "hdi89_lb": low,
                    "hdi89_ub": high,
                    "prob_below_0": float((draws < 0).mean()),
                    "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                    "max_r_hat": float(summary["r_hat"].max()),
                }
            del idata, model
            gc.collect()
        difference = np.asarray(loos["rx5day"].elpd_i) - np.asarray(loos["base"].elpd_i)
        row["elpd_gain_from_rx5day"] = float(difference.sum())
        row["dse"] = float(np.sqrt(difference.size * difference.var(ddof=1)))
        rows.append(row)
        pl.DataFrame(rows).write_csv(RESULTS / "country_placebo.csv")
    pl.Config.set_tbl_cols(12)
    print(pl.DataFrame(rows), flush=True)


if __name__ == "__main__":
    main()
