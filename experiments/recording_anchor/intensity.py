"""
Task 2026-11-27c: how much of the rise in storms listed per physical storm goes with storms being stronger or wetter?

Part 1 describes physical storms by decade: their number, the strongest wind each brought to a populated cell, the share
reaching 33 m/s (64 knots) there, and annual rx5day in the countries and years they hit.

Part 2 refits the storm recording model of task 27b part 2 on one set of rows, without and with two intensity terms:
    share_33    mean over the country-year's storms of (people under >= 33 m/s) / (people under >= 17.5 m/s)
    rx5day_z    the country-year's rx5day, z-scored within the country over 1981-2023
Each is fitted without and with country effects. The earthquake curve comes from the saved 27b fits (the hazards share
no parameter), paired with the storm draws as independent.

Needs: tropical_cyclones/storm_winds.py and recording_anchor/curves.py (its saved fits) to have run.
Usage: ``pixi run python experiments/recording_anchor/intensity.py``
"""

import gc

from pathlib import Path

import arviz as az
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt

from curves import CACHE, COVARIATES, EARLY, RECENT, SAMPLE_KWARGS, YEARS, build_rows, interval, relative, summarise
from scipy import sparse

from climate_risk.data.covariate_table import PolygonReducer
from climate_risk.data.global_population import nearest_epoch
from climate_risk.sample import sample_or_load

FITS = CACHE / "idata" / "storm_intensity"
RESULTS = Path("results/2026-11-27c-storm-intensity")
STORM_YEARS = np.arange(1981, 2026)
HURRICANE = 33.0
BASE_TERMS = ["ln_gdp_pc", "ln_exposed"]
INTENSITY_TERMS = ["share_33", "rx5day_z"]
DECADES = ((1981, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2025))


def storm_tables() -> tuple[pl.DataFrame, pl.DataFrame]:
    """One row per storm (over all populated cells) and one per country-year (means over its storms)."""
    cells = np.load(COVARIATES / "tc_cells.npz")
    lon, lat = cells["longitude"], cells["latitude"]
    countries = gpd.read_file(COVARIATES / "global" / "boundaries_country.gpkg").reset_index(drop=True)
    reducer = PolygonReducer(countries.geometry, lon, lat)
    lat_rank, lon_rank = np.argsort(reducer.lat_order), np.argsort(reducer.lon_order)
    flat = lat_rank[cells["row"]] * len(lon) + lon_rank[cells["column"]]
    area = reducer.weights[:, flat].tocsr()
    share = area @ sparse.diags(1.0 / np.cos(np.radians(lat[cells["row"]])))  # covered fraction of each cell
    member = (area > 0).astype(np.float64)

    storms, country_years = [], []
    for year in STORM_YEARS:
        saved = np.load(COVARIATES / "tc_storm_winds" / f"{year}.npz")
        n_storms = len(saved["sid"])
        shape = (n_storms, len(flat))
        strong = saved["wind"] >= HURRICANE
        hits = sparse.csr_matrix((np.ones(len(strong)), (saved["storm"], saved["cell"])), shape=shape)
        hits_strong = sparse.csr_matrix(
            (np.ones(int(strong.sum())), (saved["storm"][strong], saved["cell"][strong])), shape=shape
        )
        strongest = np.zeros(n_storms)
        np.maximum.at(strongest, saved["storm"], saved["wind"])
        reached_any = strongest > 0
        storms.append(
            pl.DataFrame({"sid": saved["sid"][reached_any], "year": int(year), "max_wind": strongest[reached_any]})
        )

        grid = np.load(COVARIATES / "global" / f"population_era5_daily_{nearest_epoch(int(year))}.npy")
        people = share @ sparse.diags(grid[cells["row"], cells["column"]])
        reached = ((hits @ member.T) > 0).toarray()
        exposed = (hits @ people.T).toarray()
        exposed_strong = (hits_strong @ people.T).toarray()
        counted = reached & (exposed > 0)
        ratio = np.divide(exposed_strong, exposed, out=np.zeros_like(exposed), where=counted)
        n = counted.sum(axis=0)
        use = reached.sum(axis=0) > 0
        country_years.append(
            pl.DataFrame(
                {
                    "ISO": countries["GID_0"].to_numpy()[use],
                    "year": int(year),
                    "storms": reached.sum(axis=0)[use],
                    "share_33": np.divide(ratio.sum(axis=0), n, out=np.zeros(len(n)), where=n > 0)[use],
                }
            )
        )
    return pl.concat(storms), pl.concat(country_years)


def rainfall() -> pl.DataFrame:
    """Population-weighted rx5day per country-year: millimetres, and z-scored within country over 1981-2023."""
    table = pl.read_parquet(COVARIATES / "global_country_year.parquet").select(
        "ISO", pl.col("year").cast(pl.Int64), pl.col("rx5day_popmean").alias("rx5day_mm")
    )
    base = table.filter(pl.col("year").is_between(int(YEARS[0]), int(YEARS[-1])))
    scale = base.group_by("ISO").agg(pl.col("rx5day_mm").mean().alias("mean"), pl.col("rx5day_mm").std().alias("sd"))
    return (
        table.join(scale, on="ISO", how="left")
        .with_columns(((pl.col("rx5day_mm") - pl.col("mean")) / pl.col("sd")).alias("rx5day_z"))
        .select("ISO", "year", "rx5day_mm", "rx5day_z")
    )


def describe(storms: pl.DataFrame, country_years: pl.DataFrame, rain: pl.DataFrame) -> None:
    """Decade values and linear trends per decade, with intervals from resampling whole years."""
    wet = country_years.join(rain, on=["ISO", "year"], how="inner").drop_nulls(["rx5day_mm", "rx5day_z"])
    yearly = (
        storms.group_by("year")
        .agg(
            pl.len().alias("n"),
            pl.col("max_wind").sum().alias("wind"),
            (pl.col("max_wind") >= HURRICANE).sum().alias("strong"),
        )
        .join(country_years.group_by("year").agg(pl.col("storms").sum().alias("cases")), on="year")
        .join(
            wet.group_by("year").agg(
                (pl.col("rx5day_mm") * pl.col("storms")).sum().alias("mm"),
                (pl.col("rx5day_z") * pl.col("storms")).sum().alias("z"),
                pl.col("storms").sum().alias("wet_cases"),
            ),
            on="year",
        )
        .sort("year")
    )
    column = {name: yearly[name].to_numpy().astype(float) for name in yearly.columns}
    measures = {
        "storms per year": ("n", None),
        "storm-country cases per year": ("cases", None),
        "mean strongest wind over populated cells (m/s)": ("wind", "n"),
        "share of storms reaching 33 m/s": ("strong", "n"),
        "rx5day in storm country-years (mm)": ("mm", "wet_cases"),
        "rx5day in storm country-years (within-country z)": ("z", "wet_cases"),
    }
    years = column["year"]
    rng = np.random.default_rng(1)

    def value(top: str, bottom: str | None, rows: np.ndarray) -> float:
        return float(
            column[top][rows].mean() if bottom is None else column[top][rows].sum() / column[bottom][rows].sum()
        )

    decade_rows, trend_rows = [], []
    for label, (top, bottom) in measures.items():
        for first, last in DECADES:
            rows = np.flatnonzero((years >= first) & (years <= last))
            draws = np.array([value(top, bottom, rng.choice(rows, len(rows))) for _ in range(4000)])
            low, high = np.quantile(draws, [0.055, 0.945])
            decade_rows.append(
                {"measure": label, "years": f"{first}-{last}", "value": value(top, bottom, rows), "lb": low, "ub": high}
            )
        series = column[top] if bottom is None else column[top] / column[bottom]
        weight = np.ones(len(years)) if bottom is None else column[bottom]
        slopes = []
        for _ in range(4000):
            pick = rng.integers(0, len(years), len(years))
            slopes.append(10 * np.polyfit(years[pick], series[pick], 1, w=np.sqrt(weight[pick]))[0])
        low, high = np.quantile(slopes, [0.055, 0.945])
        central = 10 * np.polyfit(years, series, 1, w=np.sqrt(weight))[0]
        trend_rows.append({"measure": label, "change_per_decade": float(central), "lb": low, "ub": high})
    pl.DataFrame(decade_rows).write_csv(RESULTS / "storms_by_decade.csv")
    pl.DataFrame(trend_rows).write_csv(RESULTS / "storm_trends.csv")
    print(pl.DataFrame(trend_rows), flush=True)


def build_model(rows: pd.DataFrame, terms: list[str], *, country: bool) -> pm.Model:
    """The 27b storm recording model with the given covariates."""
    year = rows["year"].to_numpy() - YEARS[0]
    iso, isos = pd.factorize(rows["ISO"], sort=True)
    centred = (rows[terms] - rows[terms].mean()).to_numpy()
    coords = {"year": YEARS, "ISO": isos, "covariate": terms, "obs_id": np.arange(len(rows))}

    with pm.Model(coords=coords) as model:
        intercept = pm.Normal("intercept", -1.0, 2.0)
        slopes = pm.Normal("beta", 0.0, 1.0, dims="covariate")
        sd = pm.HalfNormal("walk_sd", sigma=0.3)
        step = pm.Normal("walk_step", 0.0, 1.0, shape=len(YEARS) - 1)
        curve = pm.Deterministic("curve", pt.concatenate([pt.zeros(1), pt.cumsum(step * sd)]), dims="year")
        log_p = intercept + curve[year] + pt.as_tensor(centred) @ slopes
        if country:
            spread = pm.HalfNormal("country_sd", 1.0)
            offset = pm.Normal("country_offset", 0.0, 1.0, dims="ISO")
            log_p = log_p + spread * offset[iso]
        mu = rows["physical"].to_numpy() * pt.exp(pt.clip(log_p, -20.0, 5.0))
        pm.Poisson("y", mu=mu, observed=rows["recorded"].to_numpy().astype(int), dims="obs_id")

    return model


def log_change(curve: np.ndarray) -> np.ndarray:
    """Recent minus 1981-89 level of a log curve (draws x years)."""
    return curve[:, RECENT].mean(axis=1) - curve[:, EARLY].mean(axis=1)


def earthquake_changes(suffix: str) -> np.ndarray:
    idata = az.from_netcdf(CACHE / "idata" / "recording_curves" / f"separate{suffix}.nc")
    curve = idata["posterior"]["curve"].stack(s=("chain", "draw")).transpose("s", "year", "hazard")
    changes = log_change(relative(curve.to_numpy())[:, :, list(curve["hazard"].to_numpy()).index("earthquake")])
    del idata
    return changes


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    storms, country_years = storm_tables()
    rain = rainfall()
    describe(storms, country_years, rain)

    rows = (
        build_rows()
        .filter(pl.col("hazard") == "storm")
        .join(country_years, on=["ISO", "year"], how="left")
        .join(rain.select("ISO", "year", "rx5day_z"), on=["ISO", "year"], how="left")
    )
    before = rows.height
    assert (rows["physical"] == rows["storms"]).all(), "the two storm counts disagree"
    rows = rows.drop_nulls(INTENSITY_TERMS).filter(pl.col("rx5day_z").is_finite()).sort("ISO", "year")
    frame = rows.to_pandas()

    # Intensity in the two compared periods, weighted by physical storms.
    levels = {}
    for label, (first, last) in {"1981-89": (1981, 1989), "2015-23": (2015, 2023)}.items():
        part = frame[frame["year"].between(first, last)]
        levels[label] = {term: float(np.average(part[term], weights=part["physical"])) for term in INTENSITY_TERMS}
    pl.DataFrame([{"period": k, **v} for k, v in levels.items()]).write_csv(RESULTS / "intensity_by_period.csv")
    shift = np.array([levels["2015-23"][t] - levels["1981-89"][t] for t in INTENSITY_TERMS])

    models, slopes, changes, loos = [], [], [], {}
    rng = np.random.default_rng(1)
    for suffix, country in (("", False), ("_country", True)):
        results = {}
        for label, terms in (("without", BASE_TERMS), ("with", [*BASE_TERMS, *INTENSITY_TERMS])):
            name = f"{label}{suffix}"
            print(f"== {name}", flush=True)
            model = build_model(frame, terms, country=country)
            idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
            loos[name] = az.loo(idata, var_name="y", pointwise=True)
            diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
            posterior = idata["posterior"]
            curve = posterior["curve"].stack(s=("chain", "draw")).transpose("s", "year").to_numpy()
            beta = posterior["beta"].stack(s=("chain", "draw")).transpose("s", "covariate").to_numpy()
            results[label] = (log_change(curve), beta)
            for k, term in enumerate(terms):
                slopes.append({"model": name, "term": term, **summarise(beta[:, k])})
            models.append(
                {
                    "model": name,
                    "rows": len(frame),
                    "rows_dropped": before - len(frame),
                    "physical": int(frame["physical"].sum()),
                    "recorded": int(frame["recorded"].sum()),
                    "elpd": float(loos[name].elpd),
                    "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                    "max_r_hat": float(diagnostics["r_hat"].max()),
                }
            )
            del idata, model, posterior
            gc.collect()

        quake = earthquake_changes(suffix)
        order = rng.permutation(len(quake))
        without, with_terms = results["without"][0], results["with"][0]
        # Within the intensity model: the change in log detection that the shift in intensity accounts for.
        explained = results["with"][1][:, len(BASE_TERMS) :] @ shift
        quantities = {
            "storm change without intensity": np.exp(without),
            "storm change with intensity (upper bound on reporting)": np.exp(with_terms),
            "factor from the intensity shift (within the model)": np.exp(explained),
            "share of the log rise going with intensity": explained / (explained + with_terms),
            "storm / earthquake change without intensity": np.exp(without - quake[order]),
            "storm / earthquake change with intensity": np.exp(with_terms - quake[order]),
        }
        for quantity, draws in quantities.items():
            low, high = interval(draws)
            changes.append(
                {
                    "country_effects": country,
                    "quantity": quantity,
                    "median": float(np.median(draws)),
                    "lb": low,
                    "ub": high,
                }
            )
        pl.DataFrame(models).write_csv(RESULTS / "models.csv")
        pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")
        pl.DataFrame(changes).write_csv(RESULTS / "changes.csv")

    comparisons = []
    for suffix in ("", "_country"):
        difference = np.asarray(loos[f"with{suffix}"].elpd_i) - np.asarray(loos[f"without{suffix}"].elpd_i)
        comparisons.append(
            {
                "model": f"with{suffix}",
                "against": f"without{suffix}",
                "elpd_difference": float(difference.sum()),
                "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
            }
        )
    pl.DataFrame(comparisons).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(40)
    pl.Config.set_fmt_str_lengths(70)
    for table in (changes, slopes, comparisons, models):
        print(pl.DataFrame(table), flush=True)


if __name__ == "__main__":
    main()
