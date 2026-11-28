"""
Task 2026-11-28c: the 27c storm test again, with intensity measured from outside EM-DAT and without 27c's two terms.

Part 5 describes physical storms by decade with each new measure and its linear trend.

Part 6 refits the 27c storm recording model on the same rows. Covariates per country-year are means over its storms:
    sat_wind    satellite (ADT-HURSAT) wind near the country, m/s
    rain        ln(1 + rain along the track, mm)
    surge       largest surge at nearby coastal stations, m (0 if the country-year has no storm with one)
    hours       ln hours within 300 km of populated land
    speed       mean forward speed there, m/s
each divided by its standard deviation over the rows, plus the share of storms without a satellite estimate and the
share without a coastal surge station. Models:
    without          income and exposed people only
    satellite        all measures, satellite wind in every year (the record reaches 2024, the model ends in 2023)
    satellite_2017   satellite wind to 2017; from 2018 the IBTrACS wind near the country, put on the satellite scale
                     by a line fitted over the cases of 1981-2017 that have both
Each without and with country effects.

Needs: storm_intensity_v2/measures.py and recording_anchor/curves.py (its saved fits) to have run.
Usage: ``pixi run python experiments/recording_anchor/intensity_v2.py``
"""

import gc

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import polars as pl

from curves import CACHE, COVARIATES, SAMPLE_KWARGS, build_rows, interval, summarise
from intensity import BASE_TERMS, build_model, earthquake_changes, log_change, rainfall

from climate_risk.sample import sample_or_load

CASES = COVARIATES / "storm_v2"
FITS = CACHE / "idata" / "storm_intensity_v2"
RESULTS = Path("results/2026-11-28c-storm-intensity-v2")
MEASURES = ["sat_wind", "rain", "surge", "hours", "speed"]
COVERAGE = ["no_satellite", "no_surge"]
STRENGTH = ["sat_wind", "rain", "surge"]
EARLY = (1981, 1989)
LATE = (2015, 2023)
DECADES = ((1981, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2025))
SPLIT = 2017
HURRICANE = 33.0
DRAWS = 4000


def to_satellite_scale(cases: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Add ``wind_2017``: satellite wind to 2017, afterwards the IBTrACS wind put on the satellite scale."""
    both = cases.filter((pl.col("year") <= SPLIT) & pl.col("sat_near").is_not_null() & pl.col("ib_wind").is_not_null())
    slope, intercept = np.polyfit(both["ib_wind"].to_numpy(), both["sat_near"].to_numpy(), 1)
    fit = {
        "cases": both.height,
        "slope": float(slope),
        "intercept": float(intercept),
        "correlation": float(np.corrcoef(both["ib_wind"].to_numpy(), both["sat_near"].to_numpy())[0, 1]),
    }
    return (
        cases.with_columns(
            pl.when(pl.col("year") <= SPLIT)
            .then(pl.col("sat_near"))
            .otherwise(intercept + slope * pl.col("ib_wind"))
            .alias("wind_2017")
        ),
        fit,
    )


def country_years(cases: pl.DataFrame) -> pl.DataFrame:
    """Means over each country-year's storms."""
    return (
        cases.group_by("ISO", "year")
        .agg(
            pl.len().alias("storms"),
            pl.col("sat_near").mean().alias("sat_wind"),
            pl.col("wind_2017").mean().alias("sat_wind_2017"),
            pl.col("rain_mm").log1p().mean().alias("rain"),
            pl.col("surge_m").mean().alias("surge"),
            pl.col("hours").clip(lower_bound=1).log().mean().alias("hours"),
            pl.col("speed_ms").mean().alias("speed"),
            pl.col("sat_near").is_null().mean().alias("no_satellite"),
            pl.col("wind_2017").is_null().mean().alias("no_satellite_2017"),
            pl.col("surge_m").is_null().mean().alias("no_surge"),
            # A storm whose wind reached the country while its centre stayed beyond 300 km has no days to sum.
            (pl.col("rain_mm").is_null() & (pl.col("hours") > 0)).sum().alias("no_rain"),
        )
        .sort("ISO", "year")
    )


def describe(cases: pl.DataFrame, storms: pl.DataFrame) -> None:
    """Decade values and linear trends per decade, with intervals from resampling whole years."""
    physical = storms.join(cases.select("sid").unique(), on="sid", how="semi")
    # Each measure as (table, numerator, denominator) summed by year.
    measures = {
        "satellite lifetime maximum wind, per storm (m/s)": (physical, "sat_life", pl.col("sat_life").is_not_null()),
        "share of storms with satellite lifetime maximum of 33 m/s or more": (
            physical,
            pl.col("sat_life") >= HURRICANE,
            pl.col("sat_life").is_not_null(),
        ),
        "major share: satellite fixes at 96 kt or more among those at 64 kt or more": (
            physical,
            "fixes_96",
            "fixes_64",
        ),
        "satellite wind near the country (m/s)": (cases, "sat_near", pl.col("sat_near").is_not_null()),
        "share of cases with satellite wind near of 33 m/s or more": (
            cases,
            pl.col("sat_near") >= HURRICANE,
            pl.col("sat_near").is_not_null(),
        ),
        "IBTrACS wind near the country (m/s), for comparison": (cases, "ib_wind", pl.col("ib_wind").is_not_null()),
        "rain along the track (mm)": (cases, "rain_mm", pl.col("rain_mm").is_not_null()),
        "largest surge nearby (m)": (cases, "surge_m", pl.col("surge_m").is_not_null()),
        "hours within 300 km of populated land": (cases, "hours", pl.col("hours").is_not_null()),
        "forward speed there (m/s)": (cases, "speed_ms", pl.col("speed_ms").is_not_null()),
    }
    rng = np.random.default_rng(1)
    decade_rows, trend_rows = [], []
    for label, (table, top, bottom) in measures.items():
        top_expr = pl.col(top) if isinstance(top, str) else top
        bottom_expr = pl.col(bottom) if isinstance(bottom, str) else bottom
        yearly = (
            table.group_by("year")
            .agg(top_expr.cast(pl.Float64).sum().alias("top"), bottom_expr.cast(pl.Float64).sum().alias("bottom"))
            .sort("year")
        )
        # A year the source does not cover has no denominator; 2024 satellite cover is partial and is noted.
        yearly = yearly.filter(pl.col("bottom") > 0)
        years, up, down = (yearly[name].to_numpy().astype(float) for name in ("year", "top", "bottom"))
        for first, last in DECADES:
            rows = np.flatnonzero((years >= first) & (years <= last))
            if not len(rows):
                continue
            picks = rng.choice(rows, (DRAWS, len(rows)))
            low, high = np.quantile(up[picks].sum(axis=1) / down[picks].sum(axis=1), [0.055, 0.945])
            decade_rows.append(
                {
                    "measure": label,
                    "years": f"{int(years[rows].min())}-{int(years[rows].max())}",
                    "value": float(up[rows].sum() / down[rows].sum()),
                    "lb": float(low),
                    "ub": float(high),
                }
            )
        series, weight = up / down, np.sqrt(down)
        slopes = []
        for _ in range(DRAWS):
            pick = rng.integers(0, len(years), len(years))
            slopes.append(10 * np.polyfit(years[pick], series[pick], 1, w=weight[pick])[0])
        low, high = np.quantile(slopes, [0.055, 0.945])
        trend_rows.append(
            {
                "measure": label,
                "years": f"{int(years.min())}-{int(years.max())}",
                "change_per_decade": float(10 * np.polyfit(years, series, 1, w=weight)[0]),
                "lb": float(low),
                "ub": float(high),
            }
        )
    pl.DataFrame(decade_rows).write_csv(RESULTS / "storms_by_decade.csv")
    pl.DataFrame(trend_rows).write_csv(RESULTS / "storm_trends.csv")
    print(pl.DataFrame(trend_rows), flush=True)


def model_frame(table: pl.DataFrame, variant: str) -> tuple[pl.DataFrame, dict]:
    """Rows with the covariates of one variant, scaled; a missing measure takes the mean, so it adds nothing."""
    if variant == "satellite_2017":
        table = table.with_columns(
            pl.col("sat_wind_2017").alias("sat_wind"), pl.col("no_satellite_2017").alias("no_satellite")
        )
    scales = {}
    columns = []
    for term in MEASURES:
        values = table[term]
        if term == "surge":
            values = values.fill_null(0.0)
        mean, sd = float(values.mean()), float(values.std())
        scales[term] = sd
        columns.append(((values.fill_null(mean) - mean) / sd).alias(term))
    return table.with_columns(columns), scales


def period_mean(data: pd.DataFrame, term: str, years: tuple[int, int]) -> float:
    """Mean of a covariate over the rows of a period, weighted by physical storms."""
    part = data[data["year"].between(*years)]
    return float(np.average(part[term], weights=part["physical"]))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    cases, scale_fit = to_satellite_scale(pl.read_parquet(CASES / "cases_measures.parquet"))
    pl.DataFrame([scale_fit]).write_csv(RESULTS / "ibtracs_to_satellite.csv")
    describe(cases, pl.read_parquet(CASES / "storms.parquet"))

    # The rows of 27c: storm country-years with GDP and a within-country rainfall z.
    rows = (
        build_rows()
        .filter(pl.col("hazard") == "storm")
        .join(rainfall().select("ISO", "year", "rx5day_z"), on=["ISO", "year"], how="left")
    )
    before = rows.height
    rows = rows.filter(pl.col("rx5day_z").is_finite()).join(country_years(cases), on=["ISO", "year"], how="left")
    assert (rows["physical"] == rows["storms"]).all(), "the two storm counts disagree"
    assert rows["no_rain"].sum() == 0, "rain is missing for some storms: has storm_rain.py finished?"
    rows = rows.sort("ISO", "year")

    # Coverage and the level of each measure in the two compared periods, weighted by physical storms.
    levels = []
    for label, (first, last) in {"1981-89": (1981, 1989), "2015-23": (2015, 2023)}.items():
        part = rows.filter(pl.col("year").is_between(first, last))
        weight = part["physical"].to_numpy()
        record: dict = {"period": label}
        for term in [*MEASURES, "sat_wind_2017", *COVERAGE]:
            values = part[term].to_numpy().astype(float)
            known = np.isfinite(values)
            record[term] = float(np.average(values[known], weights=weight[known]))
        levels.append(record)
    pl.DataFrame(levels).write_csv(RESULTS / "intensity_by_period.csv")

    models, slopes, changes, loos = [], [], [], {}
    rng = np.random.default_rng(1)
    for suffix, country in (("", False), ("_country", True)):
        quake = earthquake_changes(suffix)
        order = rng.permutation(len(quake))
        for variant in ("without", "satellite", "satellite_2017"):
            name = f"{variant}{suffix}"
            print(f"== {name}", flush=True)
            frame, scales = model_frame(rows, variant)
            terms = BASE_TERMS if variant == "without" else [*BASE_TERMS, *MEASURES, *COVERAGE]
            data = frame.to_pandas()
            model = build_model(data, list(terms), country=country)
            idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
            loos[name] = az.loo(idata, var_name="y", pointwise=True)
            diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
            posterior = idata["posterior"]
            curve = posterior["curve"].stack(s=("chain", "draw")).transpose("s", "year").to_numpy()
            beta = posterior["beta"].stack(s=("chain", "draw")).transpose("s", "covariate").to_numpy()
            change = log_change(curve)
            for k, term in enumerate(terms):
                slopes.append({"model": name, "term": term, "sd": scales.get(term), **summarise(beta[:, k])})
            models.append(
                {
                    "model": name,
                    "rows": len(data),
                    "rows_dropped": before - len(data),
                    "physical": int(data["physical"].sum()),
                    "recorded": int(data["recorded"].sum()),
                    "elpd": float(loos[name].elpd),
                    "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                    "max_r_hat": float(diagnostics["r_hat"].max()),
                }
            )
            quantities = {"storm change": np.exp(change), "storm / earthquake change": np.exp(change - quake[order])}
            if variant != "without":
                shift = np.zeros(len(terms))
                for k, term in enumerate(terms):
                    if term in MEASURES:
                        shift[k] = period_mean(data, term, LATE) - period_mean(data, term, EARLY)
                        quantities[f"factor from the shift in {term}"] = np.exp(beta[:, k] * shift[k])
                explained = beta @ shift
                quantities["factor from the intensity shift (within the model)"] = np.exp(explained)
                quantities["share of the log rise going with intensity"] = explained / (explained + change)
                strength = beta @ np.where(np.isin(terms, STRENGTH), shift, 0.0)
                quantities["factor from wind, rain and surge only"] = np.exp(strength)
                quantities["share of the log rise going with wind, rain and surge"] = strength / (explained + change)
                quantities["factor from hours and speed only"] = np.exp(explained - strength)
            # How the other covariates' shifts move the count: not intensity, but they change between models.
            for label, group in (("income and exposed people", BASE_TERMS), ("missing-data shares", COVERAGE)):
                if group[0] in terms:
                    moved = sum(
                        beta[:, terms.index(term)] * (period_mean(data, term, LATE) - period_mean(data, term, EARLY))
                        for term in group
                    )
                    quantities[f"factor from the shift in {label}"] = np.exp(moved)
            for quantity, draws in quantities.items():
                low, high = interval(draws)
                changes.append(
                    {
                        "model": variant,
                        "country_effects": country,
                        "quantity": quantity,
                        "median": float(np.median(draws)),
                        "lb": low,
                        "ub": high,
                    }
                )
            del idata, model, posterior
            gc.collect()
            pl.DataFrame(models).write_csv(RESULTS / "models.csv")
            pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")
            pl.DataFrame(changes).write_csv(RESULTS / "changes.csv")

    comparisons = []
    for suffix in ("", "_country"):
        for variant in ("satellite", "satellite_2017"):
            difference = np.asarray(loos[f"{variant}{suffix}"].elpd_i) - np.asarray(loos[f"without{suffix}"].elpd_i)
            comparisons.append(
                {
                    "model": f"{variant}{suffix}",
                    "against": f"without{suffix}",
                    "elpd_difference": float(difference.sum()),
                    "dse": float(np.sqrt(difference.size * difference.var(ddof=1))),
                }
            )
    pl.DataFrame(comparisons).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_fmt_str_lengths(70)
    for table in (changes, slopes, comparisons, models):
        print(pl.DataFrame(table), flush=True)


if __name__ == "__main__":
    main()
