"""
Task 2026-11-27b, parts 2 and 3: how the share of physical events listed in EM-DAT has changed, hazard by hazard.

    recorded ~ Poisson(physical events x detection)
    log detection = hazard intercept + random walk over years (per hazard) + b1 ln GDP per capita
                    + b2 ln population exposed per physical event          (b1, b2 per hazard)

Rows are country-years with at least one physical event, 1981-2023 (GDP ends there).
    storms       physical: cyclones reaching 17.5 m/s over the country (4d). Recorded: EM-DAT tropical cyclones of the
                 country-year (counts, not matched storm by storm). Exposed: people in the cells reached.
    earthquakes  physical: part 1's (quake, country) cases. Recorded: those matched to an EM-DAT row.
                 Exposed: the country's people within 50 km.
"recorded" is all events, or (part 3) only those with at least 100 deaths.

    separate          one random walk per hazard
    shared            one common walk plus a smaller walk of deviations per hazard
    common            one common walk, no deviations
    *_country         the same with a country effect (not in the specification; a check on the intervals)
    separate_eq_all   earthquakes counted as all EM-DAT earthquakes of the country-year, matched or not

Usage: ``pixi run python experiments/recording_anchor/curves.py``
"""

import gc

from pathlib import Path

import arviz as az
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt

from scipy import sparse
from scipy.stats import beta as beta_distribution

from climate_risk.data.covariate_table import PolygonReducer
from climate_risk.data.global_population import nearest_epoch
from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.replication_data import create_replication_data
from climate_risk.sample import sample_or_load

CACHE = Path("data")
COVARIATES = CACHE / "processed" / "covariates"
FITS = CACHE / "idata" / "recording_curves"
CURVES = Path("results/2026-11-27b-recording-curves")
HIGH = Path("results/2026-11-27b-high-impact")
SAMPLE_KWARGS = {"chains": 4, "draws": 2000, "tune": 1000, "random_seed": 1, "target_accept": 0.95}
HAZARDS = ("storm", "earthquake")
YEARS = np.arange(1981, 2024)
RECENT = (YEARS >= 2015) & (YEARS <= 2023)
EARLY = YEARS <= 1989
MIN_EXPOSED = 100.0
DEATHS = 100
COLOURS = {"storm": "#2a78d6", "earthquake": "#eb6834"}


def storm_exposure() -> pl.DataFrame:
    """Mean people reached per physical storm, by country and year."""
    cells = np.load(COVARIATES / "tc_cells.npz")
    lon, lat = cells["longitude"], cells["latitude"]
    countries = gpd.read_file(COVARIATES / "global" / "boundaries_country.gpkg").reset_index(drop=True)
    reducer = PolygonReducer(countries.geometry, lon, lat)
    lat_rank, lon_rank = np.argsort(reducer.lat_order), np.argsort(reducer.lon_order)
    flat = lat_rank[cells["row"]] * len(lon) + lon_rank[cells["column"]]
    area = reducer.weights[:, flat].tocsr()
    # The reducer's weights are coverage x cos(latitude); dividing by the cosine leaves the covered fraction.
    share = area @ sparse.diags(1.0 / np.cos(np.radians(lat[cells["row"]])))
    member = (area > 0).astype(np.float64)

    tables = []
    for year in YEARS:
        saved = np.load(COVARIATES / "tc_storm_cells" / f"{year}.npz")
        grid = np.load(COVARIATES / "global" / f"population_era5_daily_{nearest_epoch(int(year))}.npy")
        assert grid.shape == (len(lat), len(lon))
        people = grid[cells["row"], cells["column"]]
        hits = sparse.csr_matrix(
            (np.ones(len(saved["storm"])), (saved["storm"], saved["cell"])), shape=(len(saved["sid"]), len(flat))
        )
        reached = ((hits @ member.T) > 0).toarray()
        exposed = (hits @ (share @ sparse.diags(people)).T).toarray()
        storms = reached.sum(axis=0)
        use = storms > 0
        tables.append(
            pl.DataFrame(
                {
                    "ISO": countries["GID_0"].to_numpy()[use],
                    "year": int(year),
                    "physical": storms[use],
                    "exposed": (exposed * reached).sum(axis=0)[use] / storms[use],
                }
            )
        )
    return pl.concat(tables)


def build_rows() -> pl.DataFrame:
    """One row per hazard, country and year with a physical event."""
    gdp = (
        create_replication_data(CACHE)
        .select("ISO", pl.col("date").dt.year().cast(pl.Int64).alias("year"), "ln_gdp_pc")
        .drop_nulls()
    )
    events = load_emdat_events(CACHE).with_columns(pl.col("date").dt.year().cast(pl.Int64).alias("year"))
    cyclones = (
        events.filter(pl.col("Disaster Subtype") == "Tropical cyclone")
        .group_by("ISO", "year")
        .agg(pl.len().alias("recorded"), (pl.col("Deaths") >= DEATHS).sum().alias("recorded_high"))
    )
    storms = storm_exposure().join(cyclones, on=["ISO", "year"], how="left")

    quakes = pl.read_parquet(COVARIATES / "quake_pairs.parquet")
    all_listed = (
        events.filter(pl.col("Disaster Type") == "Earthquake").group_by("ISO", "year").agg(pl.len().alias("listed_all"))
    )
    earthquakes = (
        quakes.group_by("ISO", pl.col("year").cast(pl.Int64))
        .agg(
            pl.len().alias("physical"),
            pl.col("people_country").mean().alias("exposed"),
            pl.col("recorded").sum().alias("recorded"),
            (pl.col("deaths") >= DEATHS).sum().alias("recorded_high"),
        )
        .join(all_listed, on=["ISO", "year"], how="left")
    )
    rows = pl.concat(
        [
            storms.with_columns(pl.lit("storm").alias("hazard")),
            earthquakes.with_columns(pl.lit("earthquake").alias("hazard")),
        ],
        how="diagonal_relaxed",
    )
    rows = rows.filter(pl.col("year").is_between(int(YEARS[0]), int(YEARS[-1]))).with_columns(
        pl.col("recorded", "recorded_high", "listed_all").fill_null(0),
        pl.col("exposed").clip(lower_bound=MIN_EXPOSED).log().alias("ln_exposed"),
    )
    joined = rows.join(gdp, on=["ISO", "year"], how="left")
    assert joined.height == rows.height
    missing = joined.filter(pl.col("ln_gdp_pc").is_null())
    CURVES.mkdir(parents=True, exist_ok=True)
    joined.group_by("hazard").agg(
        pl.len().alias("rows_with_physical_event"),
        pl.col("ln_gdp_pc").is_null().sum().alias("rows_without_gdp"),
        pl.col("physical").sum().alias("physical_events"),
        pl.col("physical").filter(pl.col("ln_gdp_pc").is_not_null()).sum().alias("physical_used"),
        pl.col("recorded").filter(pl.col("ln_gdp_pc").is_not_null()).sum().alias("recorded_used"),
        pl.col("recorded_high").filter(pl.col("ln_gdp_pc").is_not_null()).sum().alias("recorded_high_used"),
    ).sort("hazard").write_csv(CURVES / "rows.csv")
    print(f"{missing.height} rows without GDP dropped", flush=True)
    return joined.drop_nulls("ln_gdp_pc").sort("hazard", "ISO", "year", descending=[True, False, False])


def build_model(rows: pd.DataFrame, observed: np.ndarray, *, trend: str, country: bool) -> pm.Model:
    """``trend`` is "separate", "shared" (common walk plus deviations) or "common"."""
    hazard = pd.Categorical(rows["hazard"], categories=list(HAZARDS)).codes.astype(int)
    year = rows["year"].to_numpy() - YEARS[0]
    iso, isos = pd.factorize(rows["ISO"], sort=True)
    centred = []
    for column in ("ln_gdp_pc", "ln_exposed"):
        centred.append(rows[column].to_numpy() - rows.groupby("hazard")[column].transform("mean").to_numpy())
    coords = {"hazard": list(HAZARDS), "year": YEARS, "ISO": isos, "covariate": ["ln_gdp_pc", "ln_exposed"]}
    coords["obs_id"] = np.arange(len(rows))

    with pm.Model(coords=coords) as model:
        intercept = pm.Normal("intercept", -1.0, 2.0, dims="hazard")
        slopes = pm.Normal("beta", 0.0, 1.0, dims=["hazard", "covariate"])

        def walk(name: str, scale: float, columns: int) -> pt.TensorVariable:
            sd = pm.HalfNormal(f"{name}_sd", sigma=scale, shape=columns)
            step = pm.Normal(f"{name}_step", 0.0, 1.0, shape=(len(YEARS) - 1, columns))
            return pt.concatenate([pt.zeros((1, columns)), pt.cumsum(step * sd, axis=0)])

        if trend == "separate":
            curve = walk("walk", 0.3, len(HAZARDS))
        else:
            curve = pt.repeat(walk("common_walk", 0.3, 1), len(HAZARDS), axis=1)
            if trend == "shared":
                curve = curve + walk("deviation_walk", 0.1, len(HAZARDS))
        curve = pm.Deterministic("curve", curve, dims=["year", "hazard"])
        log_p = intercept[hazard] + curve[year, hazard] + (slopes[hazard] * np.column_stack(centred)).sum(axis=1)
        if country:
            spread = pm.HalfNormal("country_sd", 1.0, dims="hazard")
            offset = pm.Normal("country_offset", 0.0, 1.0, dims=["ISO", "hazard"])
            log_p = log_p + spread[hazard] * offset[iso, hazard]
        mu = rows["physical"].to_numpy() * pt.exp(pt.clip(log_p, -20.0, 5.0))
        pm.Poisson("y", mu=mu, observed=observed, dims="obs_id")

    return model


def interval(draws: np.ndarray, mass: float = 0.89) -> tuple[float, float]:
    """Narrowest interval holding ``mass`` of the draws."""
    ordered = np.sort(draws)
    width = int(np.ceil(mass * len(ordered)))
    spans = ordered[width - 1 :] - ordered[: len(ordered) - width + 1]
    start = int(np.argmin(spans))
    return float(ordered[start]), float(ordered[start + width - 1])


def summarise(draws: np.ndarray) -> dict:
    low, high = interval(draws)
    return {"mean": float(draws.mean()), "median": float(np.median(draws)), "lb": low, "ub": high}


def relative(curve: np.ndarray) -> np.ndarray:
    """Log curve relative to its 2015-2023 average; ``curve`` is draws x years x hazards."""
    return curve - curve[:, RECENT, :].mean(axis=1, keepdims=True)


def level_rows(model: str, logs: np.ndarray) -> list[dict]:
    """Detection relative to 2015-2023 (geometric mean = 1) per year and hazard."""
    return [
        {"model": model, "hazard": hazard, "year": int(year), **summarise(np.exp(logs[:, t, h]))}
        for h, hazard in enumerate(HAZARDS)
        for t, year in enumerate(YEARS)
    ]


def change_rows(model: str, logs: np.ndarray) -> list[dict]:
    """Recent level over 1981-89 level, per hazard, and the ratio of the two hazards' changes."""
    change = logs[:, RECENT, :].mean(axis=1) - logs[:, EARLY, :].mean(axis=1)  # draws x hazards
    out = [
        {"model": model, "quantity": f"{h}: 2015-23 over 1981-89", **summarise(np.exp(change[:, k]))}
        for k, h in enumerate(HAZARDS)
    ]
    gap = change[:, 0] - change[:, 1]
    out.append({"model": model, "quantity": "storm change over earthquake change", **summarise(np.exp(gap))})
    return out


def fit(name: str, rows: pd.DataFrame, observed: np.ndarray, folder: Path, **spec: object):
    """Sample one model and return its relative curves, LOO, diagnostics row and slope rows."""
    print(f"== {name}", flush=True)
    model = build_model(rows, observed, **spec)  # type: ignore[arg-type]
    idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
    loo = az.loo(idata, var_name="y", pointwise=True)
    diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
    posterior = idata["posterior"]
    curve = posterior["curve"].stack(s=("chain", "draw")).transpose("s", "year", "hazard").to_numpy()
    info = {
        "model": name,
        "observations": len(rows),
        "events_recorded": int(observed.sum()),
        "elpd": float(loo.elpd),
        "pareto_k_gt_0.7": int((loo.pareto_k > 0.7).sum()),
        "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
        "max_r_hat": float(diagnostics["r_hat"].max()),
        "min_ess": float(diagnostics["ess_bulk"].min()),
    }
    slopes = [
        {
            "model": name,
            "hazard": hazard,
            "term": term,
            **summarise(posterior["beta"].sel(hazard=hazard, covariate=term).to_numpy().ravel()),
        }
        for hazard in HAZARDS
        for term in ("ln_gdp_pc", "ln_exposed")
    ]
    del idata, model, posterior
    gc.collect()
    return relative(curve), loo, info, slopes


def compare(first: str, second: str, loos: dict) -> dict:
    difference = np.asarray(loos[first].elpd_i) - np.asarray(loos[second].elpd_i)
    return {
        "model": first,
        "against": second,
        "elpd_difference": float(difference.sum()),
        "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
    }


def plot(table: pl.DataFrame, models: list[tuple[str, str]], path: Path, title: str) -> None:
    """One panel per model, one line and 89% band per hazard."""
    figure, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), sharey=True, squeeze=False)
    for axis, (model, label) in zip(axes[0], models, strict=True):
        for hazard in HAZARDS:
            part = table.filter((pl.col("model") == model) & (pl.col("hazard") == hazard)).sort("year")
            year = part["year"].to_numpy()
            axis.fill_between(year, part["lb"], part["ub"], color=COLOURS[hazard], alpha=0.18, linewidth=0)
            axis.plot(year, part["median"], color=COLOURS[hazard], linewidth=2, label=hazard)
        axis.axhline(1.0, color="#888888", linewidth=0.8, linestyle="--")
        axis.set_title(label, fontsize=10)
        axis.set_yscale("log")
        ticks = [0.25, 0.5, 1, 2, 4]
        axis.set_yticks(ticks, [str(t) for t in ticks])
        axis.minorticks_off()
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axes[0][0].set_ylabel("relative to 2015-2023")
    axes[0][0].legend(frameon=False)
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    FITS.mkdir(parents=True, exist_ok=True)
    HIGH.mkdir(parents=True, exist_ok=True)
    frame = build_rows()
    rows = frame.to_pandas()
    eq_all = np.where(rows["hazard"] == "earthquake", rows["listed_all"], rows["recorded"]).astype(int)

    # Part 2: all events.
    plan = {
        f"{trend}{'_country' if country else ''}": dict(trend=trend, country=country)
        for country in (False, True)
        for trend in ("separate", "shared", "common")
    }
    logs, loos, info, slopes, levels, changes = {}, {}, [], [], [], []
    for name, spec in {**plan, "separate_eq_all": dict(trend="separate", country=False)}.items():
        observed = eq_all if name == "separate_eq_all" else rows["recorded"].to_numpy().astype(int)
        logs[name], loos[name], row, slope = fit(name, rows, observed, CURVES, **spec)
        info.append(row)
        slopes += slope
        levels += level_rows(name, logs[name])
        changes += change_rows(name, logs[name])
        pl.DataFrame(info).write_csv(CURVES / "models.csv")
        pl.DataFrame(slopes).write_csv(CURVES / "slopes.csv")
        pl.DataFrame(levels).write_csv(CURVES / "curves.csv")
        pl.DataFrame(changes).write_csv(CURVES / "changes.csv")
    pl.DataFrame(
        [
            compare(f"{a}{s}", f"{b}{s}", loos)
            for s in ("", "_country")
            for a, b in (("shared", "separate"), ("common", "separate"))
        ]
        + [compare("separate_country", "separate", loos)]
    ).write_csv(CURVES / "loo.csv")
    plot(
        pl.DataFrame(levels),
        [("separate", "As specified"), ("separate_country", "With country effects")],
        CURVES / "recording_curves.png",
        "Events listed in EM-DAT per physical event (89% bands)",
    )

    # Part 3: events with at least 100 deaths, and what is left over for reporting.
    high_info, high_slopes, high_levels, high_changes, reporting = [], [], [], [], []
    observed = rows["recorded_high"].to_numpy().astype(int)
    for suffix, country in (("", False), ("_country", True)):
        name = f"high_separate{suffix}"
        high, _, row, slope = fit(name, rows, observed, HIGH, trend="separate", country=country)
        high_info.append(row)
        high_slopes += slope
        high_levels += level_rows(name, high)
        high_changes += change_rows(name, high)
        # The two fits share no parameters, so their draws are paired as independent.
        order = np.random.default_rng(1).permutation(len(high))
        gap = logs[f"separate{suffix}"] - high[order]
        reporting += level_rows(f"reporting{suffix}", gap)
        high_changes += change_rows(f"reporting{suffix}", gap)
        pl.DataFrame(high_info).write_csv(HIGH / "models.csv")
        pl.DataFrame(high_slopes).write_csv(HIGH / "slopes.csv")
        pl.DataFrame(high_levels + reporting).write_csv(HIGH / "curves.csv")
        pl.DataFrame(high_changes).write_csv(HIGH / "changes.csv")

    shares = (
        frame.group_by("hazard", (pl.col("year") // 10 * 10).alias("decade"))
        .agg(pl.col("physical").sum(), pl.col("recorded").sum(), pl.col("recorded_high").sum())
        .sort("hazard", "decade")
    )
    bounds = [
        beta_distribution.ppf(q, shares["recorded_high"] + 0.5, shares["physical"] - shares["recorded_high"] + 0.5)
        for q in (0.055, 0.945)
    ]
    shares.with_columns(
        (pl.col("recorded_high") / pl.col("physical")).alias("share_100_deaths"),
        pl.Series("lb", bounds[0]),
        pl.Series("ub", bounds[1]),
    ).write_csv(HIGH / "share_100_deaths.csv")
    table = pl.DataFrame(high_levels + reporting)
    plot(
        table,
        [("high_separate", "100+ deaths per physical event"), ("reporting", "All-events curve minus that (reporting)")],
        HIGH / "high_impact_curves.png",
        "As specified, no country effects (89% bands)",
    )


if __name__ == "__main__":
    main()
