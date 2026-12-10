"""
Does yearly temperature or evaporative demand help predict recorded droughts, beyond rain? (2026-12-08, drought tab)

The global drought occurrence model of ``model.py`` (all countries 1981-2023, country effects, a shared random-walk year
effect, Bernoulli on whether EM-DAT records a drought starting) with the rain indices of ``scenarios/drought_rain.py``
(lowest SPI-3, lowest SPI-12, last year's lowest SPI-12; population-weighted) and, added one at a time:

    t2m   ERA5-Land yearly mean 2 m air temperature of the country (population-weighted), z-scored within country
    pet   ERA5-Land yearly evaporative demand (``pet_annual``, population-weighted), z-scored within country

All fits use the same rows (those with both, so the comparison by PSIS-LOO is like for like). Also: temperature without
the shared year effect (the year effect can absorb the common warming trend, so the slope may then be learned from
differences between countries within a year only), and an earthquake placebo.

Needs: drought/hazards.py, covariates/global_country_year.py. Usage: ``pixi run python experiments/drought/temperature.py``
Output: results/2026-12-08-drought-temperature/
"""

import gc
import sys

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))

from spec import load_experiment

from climate_risk.models.blocks import add_hierarchical_effect
from climate_risk.sample import sample_or_load

drought = load_experiment("drought", "model", "drought_model")
RAIN = ["spi3_min_popmean", "spi12_min_popmean", "spi12_min_lag_popmean"]
GLOBAL = Path("data/processed/covariates/global/global_country_year.parquet")
RESULTS = Path("results/2026-12-08-drought-temperature")
FITS = drought.FITS / "temperature"
EXTRA = {"t2m": "t2m_mean_popmean", "pet": "pet_annual_popmean"}


def build_panel() -> tuple[pl.DataFrame, dict]:
    """The drought panel with temperature and evaporative demand, z-scored within country, on rows that have both."""
    panel, _ = drought.build_panel()
    table = (
        pl.read_parquet(GLOBAL)
        .select(pl.col("GID_0").alias("ISO"), "year", *EXTRA.values())
        .with_columns(pl.col("year").cast(pl.Int64))
    )
    joined = panel.join(table, on=["ISO", "year"], how="left")
    assert joined.height == panel.height
    complete = joined.drop_nulls(list(EXTRA.values()))
    raw_sd = complete.group_by("ISO").agg(*[pl.col(c).std().alias(f"{k}_sd") for k, c in EXTRA.items()])
    out = drought.within_country_z(complete, list(EXTRA.values())).sort("ISO", "year")
    # How much of each z-score is a trend shared by all countries: R-squared on year dummies.
    shares = {}
    for k, c in EXTRA.items():
        by_year = out.group_by("year").agg(pl.col(c).mean().alias("m"))
        joined_year = out.join(by_year, on="year")
        shares[k] = float(1 - ((joined_year[c] - joined_year["m"]) ** 2).sum() / (joined_year[c] ** 2).sum())
    info = {
        "rows": out.height,
        "rows_dropped": panel.height - out.height,
        "countries": out["ISO"].n_unique(),
        "drought_country_years": int(out["drought"].sum()),
        "t2m_median_sd_degC": float(raw_sd["t2m_sd"].median()),
        "pet_median_sd_mm": float(raw_sd["pet_sd"].median()),
        "t2m_share_common_to_all_countries": shares["t2m"],
        "pet_share_common_to_all_countries": shares["pet"],
        "corr_t2m_pet": float(
            np.corrcoef(out["t2m_mean_popmean"].to_numpy(), out["pet_annual_popmean"].to_numpy())[0, 1]
        ),
        "corr_t2m_spi12": float(
            np.corrcoef(out["t2m_mean_popmean"].to_numpy(), out["spi12_min_popmean"].to_numpy())[0, 1]
        ),
        "corr_pet_spi12": float(
            np.corrcoef(out["pet_annual_popmean"].to_numpy(), out["spi12_min_popmean"].to_numpy())[0, 1]
        ),
    }
    return out, info


def build_model(panel: pl.DataFrame, outcome: str, features: list[str], *, year_effect: bool = True) -> pm.Model:
    """``drought.build_model`` with the shared year effect optional."""
    if year_effect:
        return drought.build_model(panel, outcome, features)
    iso_idx, isos = pd.factorize(panel["ISO"].to_numpy(), sort=True)
    coords = {"ISO": isos, "obs_id": np.arange(panel.height), "feature": features}
    with pm.Model(coords=coords) as model:
        country_effect, _, _, _ = add_hierarchical_effect(name="country", group_dim="ISO", use_zerosum_offset=True)
        beta = pm.Normal("beta", 0.0, 1.0, dims="feature")
        linear = country_effect[iso_idx] + pt.as_tensor(panel.select(features).to_numpy()) @ beta
        probability = pm.Deterministic("p", pm.math.sigmoid(linear), dims="obs_id")
        pm.Bernoulli("y", p=probability, observed=panel[outcome].to_numpy(), dims="obs_id")
    return model


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    panel, info = build_panel()
    pl.DataFrame([info]).write_csv(RESULTS / "rows.csv")
    print(info, flush=True)

    plan = [  # name, outcome, features, shared year effect
        ("drought_rain", "drought", RAIN, True),
        ("drought_rain_t2m", "drought", [*RAIN, EXTRA["t2m"]], True),
        ("drought_rain_pet", "drought", [*RAIN, EXTRA["pet"]], True),
        ("drought_rain_noyear", "drought", RAIN, False),
        ("drought_rain_t2m_noyear", "drought", [*RAIN, EXTRA["t2m"]], False),
        ("drought_none", "drought", [], True),
        ("earthquake_none", "earthquake", [], True),
        ("earthquake_rain_t2m", "earthquake", [*RAIN, EXTRA["t2m"]], True),
    ]
    loos, models, slopes, effects = {}, [], [], []
    for name, outcome, features, with_year in plan:
        print(f"== {name}", flush=True)
        if not features and not with_year:
            continue
        model = (
            build_model(panel, outcome, features, year_effect=with_year)
            if features
            else drought.build_model(panel, outcome, [])
        )
        idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=drought.SAMPLE_KWARGS)
        assert np.array_equal(idata["observed_data"]["y"].to_numpy(), panel[outcome].to_numpy())
        loos[name] = az.loo(idata, var_name="y", pointwise=True)
        diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
        models.append(
            {
                "model": name,
                "elpd": float(loos[name].elpd),
                "pareto_k_gt_0.7": int((loos[name].pareto_k > 0.7).sum()),
                "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                "max_r_hat": float(diagnostics["r_hat"].max()),
                "min_ess": float(diagnostics["ess_bulk"].min()),
            }
        )
        if features:
            posterior = idata["posterior"].to_dataset().stack(s=("chain", "draw"))
            beta = posterior["beta"].transpose("s", "feature").to_numpy()
            p = posterior["p"].transpose("s", "obs_id").to_numpy()
            logit = np.log(p) - np.log1p(-p)
            base = logit - beta @ panel.select(features).to_numpy().T
            usual = (1.0 / (1.0 + np.exp(-base))).mean(axis=1)
            for k, feature in enumerate(features):
                low, high = drought.interval(beta[:, k])
                slopes.append(
                    {"model": name, "feature": feature, "mean": float(beta[:, k].mean()), "lb": low, "ub": high}
                )
            for k, feature in enumerate(features):
                if feature in EXTRA.values():
                    # This year's value 1 sd above usual (hotter / more evaporative demand), the rest as usual.
                    hot = (1.0 / (1.0 + np.exp(-(base + beta[:, [k]])))).mean(axis=1) / usual
                    low, high = drought.interval(hot)
                    effects.append(
                        {
                            "model": name,
                            "quantity": f"{feature} 1 sd higher, ratio of chance",
                            "median": float(np.median(hot)),
                            "lb": low,
                            "ub": high,
                        }
                    )
            del posterior, p
        del idata, model
        gc.collect()

    comparisons = []
    for new, old in (
        ("drought_rain", "drought_none"),
        ("drought_rain_t2m", "drought_rain"),
        ("drought_rain_pet", "drought_rain"),
        ("drought_rain_t2m_noyear", "drought_rain_noyear"),
        ("earthquake_rain_t2m", "earthquake_none"),
    ):
        difference = np.asarray(loos[new].elpd_i) - np.asarray(loos[old].elpd_i)
        comparisons.append(
            {
                "model": new,
                "against": old,
                "elpd_difference": float(difference.sum()),
                "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
            }
        )
    for table, name in ((slopes, "slopes"), (effects, "effects"), (models, "models"), (comparisons, "loo")):
        pl.DataFrame(table).write_csv(RESULTS / f"{name}.csv")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_fmt_str_lengths(60)
    pl.Config.set_tbl_cols(12)
    for table in (slopes, effects, comparisons, models):
        print(pl.DataFrame(table), flush=True)


if __name__ == "__main__":
    main()
