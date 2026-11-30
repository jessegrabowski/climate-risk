"""
Task 2026-11-27b, part 4: do the PHYSICAL flood and storm counts themselves move with global temperature?

    physical events of a country-year ~ NegativeBinomial(exp(country + b_gmst GMST + b_roni RONI peak + year noise))

Floods: GloFAS events of ``flood_pipeline/run.py`` (all of them, and those with 10,000+ people near, which also moves
with population). Storms: IBTrACS cyclones reaching 17.5 m/s over the country. The independent year noise stops the
many countries of one year from counting as separate evidence about temperature. Countries without any event are left
out. No EM-DAT data enters.

Usage: ``pixi run python experiments/reporting_anchor/physical_trends.py``
"""

import gc

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pymc as pm

from climate_risk.data.global_temperature import load_global_temperature
from climate_risk.sample import sample_or_load

CACHE = Path("data")
COVARIATES = CACHE / "processed" / "covariates"
FITS = CACHE / "idata" / "physical_trends"
RESULTS = Path("results/2026-11-30-anchored-temperature")
SAMPLE_KWARGS = {"chains": 4, "draws": 1000, "tune": 1000, "random_seed": 1, "target_accept": 0.95}


def series() -> dict[str, pl.DataFrame]:
    floods = pl.read_csv("results/2026-11-28d-flood-pipeline/country_year.csv")
    storms = pl.read_parquet(COVARIATES / "tc_storm_counts.parquet")
    return {
        "floods": floods.select("ISO", "year", pl.col("events").alias("count")),
        "floods_10k_people": floods.select("ISO", "year", pl.col("events_10k_people").alias("count")),
        "storms": storms.select("ISO", "year", pl.col("storms_physical").alias("count")),
    }


def build_model(data: pd.DataFrame) -> pm.Model:
    iso_idx, isos = pd.factorize(data["ISO"], sort=True)
    year_idx, years = pd.factorize(data["year"], sort=True)
    coords = {"ISO": isos, "year": years, "term": ["gmst", "roni_peak"], "obs_id": np.arange(len(data))}
    with pm.Model(coords=coords) as model:
        mean = pm.Normal("country_mean", 0.0, 3.0)
        spread = pm.HalfNormal("country_sd", 3.0)
        offset = pm.Normal("country_offset", 0.0, 1.0, dims="ISO")
        beta = pm.Normal("beta", 0.0, 1.0, dims="term")  # per degree C and per unit of RONI
        year_sd = pm.HalfNormal("year_sd", 0.3)
        noise = pm.ZeroSumNormal("year_noise", sigma=1.0, dims="year")
        # Temperature and RONI are per year, so their slopes enter at the year level.
        values = data.groupby("year", sort=True)[["gmst", "roni_peak"]].mean().to_numpy()
        yearly = pm.math.dot(values - values.mean(axis=0), beta) + year_sd * noise
        mu = pm.math.exp(mean + spread * offset[iso_idx] + yearly[year_idx])
        alpha = pm.Gamma("alpha", 2.0, 0.5)
        pm.NegativeBinomial("y", mu=mu, alpha=alpha, observed=data["count"].to_numpy(), dims="obs_id")
    return model


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    gmst = load_global_temperature(CACHE)
    roni = (
        pl.read_parquet(COVARIATES / "global_country_year.parquet")
        .group_by(pl.col("year").cast(pl.Int64))
        .agg(pl.col("roni_peak").mean())
    )
    out = []
    for name, table in series().items():
        joined = (
            table.with_columns(pl.col("year").cast(pl.Int64))
            .join(gmst.with_columns(pl.col("year").cast(pl.Int64)), on="year", how="left")
            .join(roni, on="year", how="left")
            .filter(pl.col("count").sum().over("ISO") > 0)
            .drop_nulls(["gmst", "roni_peak"])
        )
        for first in (1980, 1990):
            data = joined.filter(pl.col("year") >= first).sort("ISO", "year").to_pandas()
            label = f"{name}_{first}"
            print(f"== {label}: {len(data)} rows", flush=True)
            model = build_model(data)
            idata = sample_or_load(
                str(FITS / f"{label}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS, save_results=False
            )
            beta = idata["posterior"]["beta"]
            divergences = int(np.asarray(idata["sample_stats"]["diverging"].values).sum())
            for term in ("gmst", "roni_peak"):
                draws = np.sort(beta.sel(term=term).to_numpy().ravel())
                low, middle, high = np.quantile(draws, [0.055, 0.5, 0.945])
                out.append(
                    {
                        "series": name,
                        "from": int(data["year"].min()),
                        "to": int(data["year"].max()),
                        "rows": len(data),
                        "countries": data["ISO"].nunique(),
                        "events": int(data["count"].sum()),
                        "term": term,
                        "slope": float(middle),
                        "lb": float(low),
                        "ub": float(high),
                        "percent_per_unit": float(100 * np.expm1(middle)),
                        "percent_lb": float(100 * np.expm1(low)),
                        "percent_ub": float(100 * np.expm1(high)),
                        "divergences": divergences,
                        "r_hat": float(pm.rhat(idata, var_names=["beta"])["beta"].max()),
                    }
                )
            pl.DataFrame(out).write_csv(RESULTS / "physical_trends.csv")
            del idata, model
            gc.collect()
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(16)
    print(pl.DataFrame(out), flush=True)


if __name__ == "__main__":
    main()
