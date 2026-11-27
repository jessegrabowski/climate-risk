"""
Task 2026-11-27, part 4d: anchor EM-DAT reporting on physical storms.

Step 1, counts. Physical storms: IBTrACS storms whose modelled wind reached 17.5 m/s in at least one populated cell
overlapping the country (``tropical_cyclones/storm_cells.py``). Recorded storms: EM-DAT events of subtype "Tropical
cyclone" ("all_storms": every EM-DAT storm).

Step 2, detection. recorded ~ NegativeBinomial(physical storms x p), over country-years with at least one physical
storm, with logit p = country effect + b1 internet users + b2 mobile subscriptions + b3 (year >= 2000).
    detect            the specification asked for
    detect_all_storms the same with every EM-DAT storm
    detect_controls   plus ln population density, ln GDP per capita and ln population
    detect_walk       no reporting covariates: a random-walk year effect in their place (what the storm data say alone)
p mixes "a storm does recordable harm" with "the harm gets recorded"; only its change over time is read as detection.

Step 3, floods. Floods and geophysical events jointly (as part 4), rate multiplied by D = p(country-year's reporting
values) / p(average reporting values of 2015-2023), both for the average country, posterior mean over draws of the
``detect`` fit. The multiplier is fixed: its uncertainty is not carried into the flood fit.
    4a, 4c    D + temperature (a slope per class), without / with local hazards
    4a_free   part 4's free reporting covariates in place of D
    4a_none   neither: temperature with no reporting correction
    ye_a, ye_c  shared random-walk year effect in place of D and temperature

Usage: ``pixi run python experiments/reporting_anchor/anchor.py``
"""

import gc
import sys

from pathlib import Path

import arviz as az
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt

from scipy import sparse
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reporting_model"))

from fit import HAZARDS, INTERNET_MOBILE, NON_CLIMATE, STEP, build_panel, interval

from climate_risk.data.covariate_table import PolygonReducer
from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.models.frequency import MAX_MU, MIN_MU
from climate_risk.models.identification import _prepare, _year_index, recount_events
from climate_risk.sample import sample_or_load

CACHE = Path("data")
FITS = CACHE / "idata" / "reporting_anchor"
RESULTS = Path("results/2026-11-27-reporting-anchor")
COVARIATES = CACHE / "processed" / "covariates"
SAMPLE_KWARGS = {"chains": 4, "draws": 2000, "tune": 1000, "random_seed": 1, "target_accept": 0.95}
YEARS = range(1981, 2026)
CLASSES = ("flood", "geophysical")
TARGETS = ["count_flood", "geophysical_disasters"]
CONTROLS = ["ln_population_density", "ln_gdp_pc", "ln_population"]
REFERENCE_YEARS = (2015, 2023)


def physical_storms() -> pl.DataFrame:
    """Storms per country and year that reached 17.5 m/s over a populated cell overlapping the country."""
    cells = np.load(COVARIATES / "tc_cells.npz")
    lon, lat = cells["longitude"], cells["latitude"]
    countries = gpd.read_file(COVARIATES / "global" / "boundaries_country.gpkg").reset_index(drop=True)
    assert countries["GID_0"].is_unique, "a country with two shapes would count its storms twice"
    reducer = PolygonReducer(countries.geometry, lon, lat)
    # Position of each cyclone cell in the reducer's flattened raster (north first, longitude ascending).
    lat_rank, lon_rank = np.argsort(reducer.lat_order), np.argsort(reducer.lon_order)
    flat = lat_rank[cells["row"]] * len(lon) + lon_rank[cells["column"]]
    member = (reducer.weights[:, flat] > 0).astype(np.int32)  # countries x cyclone cells

    tables = []
    for year in YEARS:
        saved = np.load(COVARIATES / "tc_storm_cells" / f"{year}.npz")
        hits = sparse.csr_matrix(
            (np.ones(len(saved["storm"]), dtype=np.int32), (saved["storm"], saved["cell"])),
            shape=(len(saved["sid"]), len(flat)),
        )
        counts = np.asarray(((hits @ member.T) > 0).sum(axis=0)).ravel()
        tables.append(pl.DataFrame({"ISO": countries["GID_0"].to_numpy(), "year": year, "storms_physical": counts}))
    table = pl.concat(tables).sort("ISO", "year")
    table.write_parquet(COVARIATES / "tc_storm_counts.parquet")
    return table


def anchor_panel() -> pl.DataFrame:
    """Part 4's rows (complete for every model) with storm and flood counts."""
    panel = build_panel()
    events = load_emdat_events(CACHE)
    cyclones = events.filter(pl.col("Disaster Subtype") == "Tropical cyclone")
    panel = recount_events(panel, cyclones, ("Storm",), column="count_cyclone")
    panel = recount_events(panel, events, ("Storm",), column="count_storm")
    panel = recount_events(panel, events, ("Flood",), column="count_flood")
    panel = panel.join(physical_storms(), on=["ISO", "year"], how="left")
    assert panel["storms_physical"].null_count() < panel.height * 0.05, "many countries lack storm counts"
    return panel.with_columns(
        pl.col("count_cyclone", "count_storm", "count_flood").fill_null(0), pl.col("storms_physical").fill_null(0)
    )


def needed() -> list[str]:
    return [*NON_CLIMATE[:-1], "population", *INTERNET_MOBILE, "gmst", *HAZARDS]


def build_detection(rows: pl.DataFrame, scale: dict, *, target: str, controls: bool, walk: bool) -> pm.Model:
    """The storm model. ``scale`` holds the mean and sd of the reporting covariates used everywhere."""
    data = _prepare(rows, CONTROLS if controls else ["ln_population"], [target])
    assert len(data) == rows.height
    iso_idx, isos = pd.factorize(data["ISO"], sort=True)
    years, year_idx = _year_index(data)
    coords: dict[str, object] = {"obs_id": np.arange(len(data)), "ISO": isos, "year": years}
    coords["reporting"] = [*INTERNET_MOBILE, STEP]
    coords["control"] = CONTROLS

    with pm.Model(coords=coords) as model:
        mean = pm.Normal("country_mean", 0.0, 1.5)
        spread = pm.HalfNormal("country_sd", 1.0)
        offset = pm.Normal("country_offset", 0.0, 1.0, dims="ISO")
        logit = mean + spread * offset[iso_idx]
        if walk:
            sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
            step = pm.Normal("year_effect_step", 0.0, 1.0, shape=len(years) - 1)
            effect = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
            logit = logit + effect[year_idx]
        else:
            gamma = pm.Normal("gamma_reporting", 0.0, 1.0, dims="reporting")
            columns = [(data[c].to_numpy() - scale[c][0]) / scale[c][1] for c in INTERNET_MOBILE]
            logit = logit + pt.as_tensor(np.column_stack([*columns, data[STEP].to_numpy()])) @ gamma
        if controls:
            slopes = pm.Normal("beta_control", 0.0, 1.0, dims="control")
            logit = logit + pt.as_tensor(data[[f"{c}__standardized" for c in CONTROLS]].to_numpy()) @ slopes
        mu = pm.math.clip(data["storms_physical"].to_numpy() * pm.math.sigmoid(logit), MIN_MU, MAX_MU)
        alpha = pm.Gamma("alpha", 2.0, 1.0)
        pm.NegativeBinomial("y", mu=mu, alpha=alpha, observed=data[target].to_numpy(), dims="obs_id")

    return model


def multiplier_draws(posterior, scale: dict, values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    D per posterior draw for rows of (internet, mobile, step): draws x rows.

    The average country's p at the row's reporting values over its p at the reference values.
    """
    mean = posterior["country_mean"].to_numpy().ravel()
    gamma = posterior["gamma_reporting"].stack(s=("chain", "draw")).transpose("s", "reporting").to_numpy()

    def probability(table: np.ndarray) -> np.ndarray:
        z = table.copy()
        for k, name in enumerate(INTERNET_MOBILE):
            z[:, k] = (z[:, k] - scale[name][0]) / scale[name][1]
        return expit(mean[:, None] + gamma @ z.T)

    return probability(values) / probability(reference[None, :])


def trend_rows(name: str, years: np.ndarray, draws: np.ndarray) -> list[dict]:
    """Interval of the detection level (relative to 2015-2023) in every year; ``draws`` is draws x years."""
    out = []
    for k, year in enumerate(years):
        low, high = interval(draws[:, k])
        out.append({"model": name, "year": int(year), "mean": float(draws[:, k].mean()), "lb": low, "ub": high})
    return out


def run_detection(panel: pl.DataFrame, scale: dict) -> pl.DataFrame:
    """Fit the storm models, write their trends, and return the panel with D (posterior mean) as ``detection``."""
    complete = panel.drop_nulls(needed())
    rows = complete.filter(pl.col("storms_physical") > 0)
    counts = {
        "rows": rows.height,
        "countries": rows["ISO"].n_unique(),
        "physical_storms": int(rows["storms_physical"].sum()),
        "recorded_cyclones": int(rows["count_cyclone"].sum()),
        "recorded_all_storms": int(rows["count_storm"].sum()),
        "cyclones_in_rows_with_no_physical_storm": int(
            complete.filter(pl.col("storms_physical") == 0)["count_cyclone"].sum()
        ),
        "rows_recorded_above_physical": rows.filter(pl.col("count_cyclone") > pl.col("storms_physical")).height,
    }
    pl.DataFrame([counts]).write_csv(RESULTS / "storm_rows.csv")
    print(counts, flush=True)
    rows.group_by("year").agg(
        pl.col("storms_physical").sum(), pl.col("count_cyclone").sum(), pl.col("count_storm").sum()
    ).sort("year").write_csv(RESULTS / "storms_by_year.csv")

    # Reporting values for the trend: every country, blanks filled along time so the country set never changes.
    series = (
        panel.select("ISO", "year", *INTERNET_MOBILE, STEP)
        .sort("ISO", "year")
        .with_columns(pl.col(c).interpolate().forward_fill().backward_fill().over("ISO") for c in INTERNET_MOBILE)
        .drop_nulls(INTERNET_MOBILE)
    )
    series = series.filter(pl.len().over("ISO") == series["year"].n_unique())
    recent = series.filter(pl.col("year").is_between(*REFERENCE_YEARS))
    reference = np.array([*(recent[c].mean() for c in INTERNET_MOBILE), 1.0])

    plan = {
        "detect": dict(target="count_cyclone", controls=False, walk=False),
        "detect_all_storms": dict(target="count_storm", controls=False, walk=False),
        "detect_controls": dict(target="count_cyclone", controls=True, walk=False),
        "detect_walk": dict(target="count_cyclone", controls=False, walk=True),
    }
    trends, terms, models, loos, multiplier = [], [], [], {}, None
    for name, spec in plan.items():
        print(f"== {name}", flush=True)
        model = build_detection(rows, scale, **spec)
        idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
        loos[name] = az.loo(idata, var_name="y", pointwise=True)
        diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
        posterior = idata["posterior"]
        models.append(
            {
                "model": name,
                "elpd": float(loos[name].elpd),
                "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                "max_r_hat": float(diagnostics["r_hat"].max()),
            }
        )
        if spec["walk"]:
            years = posterior["year"].to_numpy()
            walk = posterior["year_effect"].stack(s=("chain", "draw")).transpose("s", "year").to_numpy()
            level = posterior["country_mean"].to_numpy().ravel()[:, None]
            use = (years >= REFERENCE_YEARS[0]) & (years <= REFERENCE_YEARS[1])
            draws = expit(level + walk) / expit(level + walk[:, use].mean(axis=1, keepdims=True))
            trends += trend_rows(name, years, draws)
        else:
            values = series.select(*INTERNET_MOBILE, STEP).to_numpy()
            by_row = multiplier_draws(posterior, scale, values, reference)
            years = np.unique(series["year"].to_numpy())
            draws = np.column_stack([by_row[:, series["year"].to_numpy() == year].mean(axis=1) for year in years])
            trends += trend_rows(name, years, draws)
            for term in posterior["reporting"].to_numpy():
                values_term = posterior["gamma_reporting"].sel(reporting=term).to_numpy().ravel()
                low, high = interval(values_term)
                terms.append(
                    {"model": name, "term": str(term), "mean": float(values_term.mean()), "lb": low, "ub": high}
                )
            if name == "detect":
                table = panel.select(*INTERNET_MOBILE, STEP).to_numpy()
                multiplier = np.concatenate(
                    [
                        multiplier_draws(posterior, scale, chunk, reference).mean(axis=0)
                        for chunk in np.array_split(table, 20)
                    ]
                )
        del idata, model, posterior
        gc.collect()
        pl.DataFrame(models).write_csv(RESULTS / "detection_models.csv")
        pl.DataFrame(trends).write_csv(RESULTS / "detection_trend.csv")
        pl.DataFrame(terms).write_csv(RESULTS / "detection_slopes.csv")

    difference = np.asarray(loos["detect_walk"].elpd_i) - np.asarray(loos["detect"].elpd_i)
    pl.DataFrame(
        [
            {
                "model": "detect_walk",
                "against": "detect",
                "elpd_difference": float(difference.sum()),
                "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
            }
        ]
    ).write_csv(RESULTS / "detection_loo.csv")
    assert multiplier is not None
    # NaN where the reporting values are blank; every flood fit drops those rows.
    return panel.with_columns(pl.Series("detection", multiplier))


def build_floods(rows: pl.DataFrame, *, temperature: bool, hazards: list[str], reporting: str) -> pm.Model:
    """Floods and geophysical events jointly. ``reporting`` is "anchor", "free", "none" or "year"."""
    features = [*NON_CLIMATE, *(["gmst"] if temperature else []), *hazards]
    free = INTERNET_MOBILE if reporting == "free" else []
    data = _prepare(rows, [*features, *free], TARGETS)
    assert len(data) == rows.height
    iso_idx, isos = pd.factorize(data["ISO"], sort=True)
    years, year_idx = _year_index(data)
    coords: dict[str, object] = {
        "feature": features,
        "reporting": [*INTERNET_MOBILE, STEP],
        "obs_id": np.arange(len(data)),
        "ISO": isos,
        "year": years,
        "disaster": list(CLASSES),
    }

    with pm.Model(coords=coords) as model:
        X = pm.Data("X", data[[f"{f}__standardized" for f in features]].to_numpy(), dims=["obs_id", "feature"])
        intercept = pm.Normal("intercept", 0.0, 1.0, dims="disaster")
        beta = pm.Normal("beta", 0.0, 1.0, dims=["feature", "disaster"])
        chol, corr, _ = pm.LKJCholeskyCov("country_cov", n=2, eta=2, sd_dist=pm.HalfNormal.dist(1.0), compute_corr=True)
        pm.Deterministic("country_corr", corr[0, 1])
        offset = pm.Normal("country_offset", 0.0, 1.0, dims=["ISO", "disaster"])
        log_rate = intercept + X @ beta + (offset @ chol.T)[iso_idx]
        scale = np.ones(len(data))
        if reporting == "year":
            sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
            step = pm.Normal("year_effect_step", 0.0, 1.0, shape=len(years) - 1)
            walk = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
            log_rate = log_rate + walk[year_idx][:, None]
        elif reporting == "free":
            columns = [data[f"{f}__standardized"].to_numpy() for f in free] + [data[STEP].to_numpy()]
            gamma = pm.Normal("gamma_reporting", 0.0, 1.0, dims="reporting")
            log_rate = log_rate + (pt.as_tensor(np.column_stack(columns)) @ gamma)[:, None]
        elif reporting == "anchor":
            scale = data["detection"].to_numpy()
        mu = pt.clip(pt.softplus(log_rate) * scale[:, None], MIN_MU, MAX_MU)
        psi = pm.Beta("psi", 1.0, 1.0, dims="disaster")
        alpha = pm.Gamma("alpha", 2.0, 1.0, dims="disaster")
        pm.ZeroInflatedNegativeBinomial(
            "y", psi=psi, mu=mu, alpha=alpha, observed=data[TARGETS].to_numpy(), dims=["obs_id", "disaster"]
        )

    return model


def run_floods(panel: pl.DataFrame) -> None:
    plan = {
        "4a": dict(temperature=True, hazards=[], reporting="anchor"),
        "4c": dict(temperature=True, hazards=HAZARDS, reporting="anchor"),
        "4a_free": dict(temperature=True, hazards=[], reporting="free"),
        "4a_none": dict(temperature=True, hazards=[], reporting="none"),
        "ye_a": dict(temperature=False, hazards=[], reporting="year"),
        "ye_c": dict(temperature=False, hazards=HAZARDS, reporting="year"),
    }
    slopes, models, comparisons, verdicts = [], [], [], []
    for sample, first in (("all", 1900), ("from1990", 1990)):
        rows = panel.filter(pl.col("year") >= first).drop_nulls(needed())
        loos = {}
        for name, spec in plan.items():  # one fit in memory at a time
            print(f"== {name} {sample}: {rows.height} rows", flush=True)
            model = build_floods(rows, **spec)
            idata = sample_or_load(str(FITS / f"{name}_{sample}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
            loos[name] = az.loo(idata, var_name="y", pointwise=True)
            diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
            models.append(
                {
                    "model": name,
                    "sample": sample,
                    "rows": rows.height,
                    "flood_events": float(rows["count_flood"].sum()),
                    "geophysical_events": float(rows["geophysical_disasters"].fill_null(0).sum()),
                    "elpd": float(loos[name].elpd),
                    "pareto_k_gt_0.7": int((loos[name].pareto_k > 0.7).sum()),
                    "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                    "max_r_hat": float(diagnostics["r_hat"].max()),
                }
            )
            posterior = idata["posterior"]
            by_class = {}
            for term in [*(["gmst"] if spec["temperature"] else []), *spec["hazards"]]:
                for disaster in CLASSES:
                    draws = posterior["beta"].sel(feature=term, disaster=disaster).to_numpy().ravel()
                    low, high = interval(draws)
                    entry = {"mean_per_sd": float(draws.mean()), "hdi89_lb": low, "hdi89_ub": high}
                    slopes.append({"model": name, "sample": sample, "term": term, "class": disaster, **entry})
                    if term == "gmst":
                        by_class[disaster] = entry
            if by_class:
                flood, geo = by_class["flood"], by_class["geophysical"]
                conditions = {
                    "geo_includes_0": geo["hdi89_lb"] <= 0 <= geo["hdi89_ub"],
                    "geo_under_third_of_flood": abs(geo["mean_per_sd"]) < abs(flood["mean_per_sd"]) / 3,
                    "flood_excludes_0": not flood["hdi89_lb"] <= 0 <= flood["hdi89_ub"],
                }
                verdicts.append({"model": name, "sample": sample, **conditions, "pass": all(conditions.values())})
            del idata, model, posterior
            gc.collect()
            pl.DataFrame(models).write_csv(RESULTS / "models.csv")
            pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")
            pl.DataFrame(verdicts).write_csv(RESULTS / "verdict.csv")
        for name, base in (("4a", "ye_a"), ("4c", "ye_c"), ("4a_free", "ye_a"), ("4a_none", "ye_a"), ("4a", "4a_free")):
            difference = (np.asarray(loos[name].elpd_i) - np.asarray(loos[base].elpd_i)).ravel()
            comparisons.append(
                {
                    "model": name,
                    "against": base,
                    "sample": sample,
                    "elpd_difference": float(difference.sum()),
                    "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
                }
            )
        pl.DataFrame(comparisons).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(12)
    for table in (slopes, verdicts, comparisons, models):
        print(pl.DataFrame(table), flush=True)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    panel = anchor_panel()
    complete = panel.drop_nulls(needed())
    scale = {c: (float(complete[c].mean()), float(complete[c].std())) for c in INTERNET_MOBILE}
    run_floods(run_detection(panel, scale))


if __name__ == "__main__":
    main()
