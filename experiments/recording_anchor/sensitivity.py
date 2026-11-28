"""
Task 2026-11-28d, part 2: does the storm excess over earthquakes survive wider rules for "physical earthquake"?

The 27b anchor (magnitude 6+, depth <= 70 km, matched to EM-DAT within 3 days) is redone for other radii and minimum
numbers of people. For each rule the earthquake recording model is refitted (the 27b "separate" model for one hazard,
without and with country effects), and the saved 28c storm curve, with its intensity measures, is divided by it.

Needs: recording_anchor/intensity_v2.py (its saved fits).
Usage: ``pixi run python experiments/recording_anchor/sensitivity.py``
"""

import gc
import logging

from pathlib import Path

import arviz as az
import numpy as np
import polars as pl

from curves import CACHE, SAMPLE_KWARGS, YEARS, interval
from earthquakes import match, physical_pairs, recorded_earthquakes
from intensity import BASE_TERMS, build_model, log_change

from climate_risk.data.usgs import load_comcat_earthquakes
from climate_risk.replication_data import create_replication_data
from climate_risk.sample import sample_or_load

FITS = CACHE / "idata" / "earthquake_sensitivity"
STORM_FITS = CACHE / "idata" / "storm_intensity_v2"
RESULTS = Path("results/2026-11-28d-earthquake-sensitivity")
RULES = {
    "50km_100k": (50.0, 100_000),
    "100km_100k": (100.0, 100_000),
    "100km_1m": (100.0, 1_000_000),
    "50km_1m": (50.0, 1_000_000),
}
BASE_RULE = "50km_100k"
STORM_VARIANTS = ("without", "satellite")
MIN_EXPOSED = 100.0
_log = logging.getLogger("earthquake_sensitivity")


def model_rows(pairs: pl.DataFrame, gdp: pl.DataFrame) -> pl.DataFrame:
    """One row per country and year with a physical earthquake and a GDP value, as in 27b."""
    return (
        pairs.group_by("ISO", pl.col("year").cast(pl.Int64))
        .agg(
            pl.len().alias("physical"),
            pl.col("people_country").mean().alias("exposed"),
            pl.col("recorded").sum().alias("recorded"),
        )
        .filter(pl.col("year").is_between(int(YEARS[0]), int(YEARS[-1])))
        .with_columns(pl.col("exposed").clip(lower_bound=MIN_EXPOSED).log().alias("ln_exposed"))
        .join(gdp, on=["ISO", "year"], how="inner")
        .sort("ISO", "year")
    )


def curve_change(path: Path) -> np.ndarray:
    """Draws of the log change, 2015-23 over 1981-89, of a saved fit with a single curve."""
    idata = az.from_netcdf(path)
    curve = idata["posterior"]["curve"].stack(s=("chain", "draw")).transpose("s", "year").to_numpy()
    del idata
    return log_change(curve)


def row(rule: str, country: bool, quantity: str, draws: np.ndarray) -> dict:
    low, high = interval(draws)
    return {
        "rule": rule,
        "country_effects": country,
        "quantity": quantity,
        "median": float(np.median(draws)),
        "lb": low,
        "ub": high,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FITS.mkdir(parents=True, exist_ok=True)
    gdp = (
        create_replication_data(CACHE)
        .select("ISO", pl.col("date").dt.year().cast(pl.Int64).alias("year"), "ln_gdp_pc")
        .drop_nulls()
    )
    quakes = load_comcat_earthquakes(CACHE)
    recorded = recorded_earthquakes()
    deadly = np.flatnonzero((recorded["deaths"].fill_null(0) >= 100).to_numpy())

    counts, rows_of = [], {}
    missed: set[int] = set()
    for rule, (radius, people) in RULES.items():  # the base rule comes first
        _, pairs, _ = physical_pairs(quakes, radius, people)
        matched = match(pairs, recorded)
        found = set(matched.values())
        if rule == BASE_RULE:
            missed = {int(r) for r in deadly if int(r) not in found}
        pairs = pairs.with_columns(pl.Series("recorded", [p in matched for p in range(pairs.height)]))
        rows_of[rule] = model_rows(pairs, gdp)
        counts.append(
            {
                "rule": rule,
                "radius_km": radius,
                "min_people": people,
                "physical_cases": pairs.height,
                "listed": len(matched),
                "share_listed": len(matched) / pairs.height,
                "share_listed_1981_89": float(pairs.filter(pl.col("year") <= 1989)["recorded"].mean()),
                "share_listed_2015_23": float(pairs.filter(pl.col("year").is_between(2015, 2023))["recorded"].mean()),
                "emdat_earthquakes": recorded.height,
                "model_rows": rows_of[rule].height,
                "model_physical": int(rows_of[rule]["physical"].sum()),
                "model_recorded": int(rows_of[rule]["recorded"].sum()),
                "of_base_missed_deadly_now_matched": len(missed & found),
                "base_missed_deadly": len(missed),
                "deadly_unmatched": sum(int(r) not in found for r in deadly),
                "deadly_total": len(deadly),
            }
        )
        pl.DataFrame(counts).write_csv(RESULTS / "rules.csv")
        _log.info("%s", counts[-1])

    changes, models = [], []
    rng = np.random.default_rng(1)
    for suffix, country in (("", False), ("_country", True)):
        storms = {variant: curve_change(STORM_FITS / f"{variant}{suffix}.nc") for variant in STORM_VARIANTS}
        for rule in RULES:
            name = f"{rule}{suffix}"
            frame = rows_of[rule].to_pandas()
            model = build_model(frame, BASE_TERMS, country=country)
            idata = sample_or_load(str(FITS / f"{name}.nc"), model=model, sample_kwargs=SAMPLE_KWARGS)
            assert np.array_equal(idata["observed_data"]["y"].to_numpy(), frame["recorded"].to_numpy())
            diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
            models.append(
                {
                    "model": name,
                    "rows": len(frame),
                    "divergences": int(np.asarray(idata["sample_stats"]["diverging"].values).sum()),
                    "max_r_hat": float(diagnostics["r_hat"].max()),
                    "min_ess": float(diagnostics["ess_bulk"].min()),
                }
            )
            curve = idata["posterior"]["curve"].stack(s=("chain", "draw")).transpose("s", "year").to_numpy()
            quake = log_change(curve)
            del idata, model
            gc.collect()
            changes.append(row(rule, country, "earthquake change", np.exp(quake)))
            order = rng.permutation(len(quake))  # the two hazards share no parameter
            for variant, storm in storms.items():
                label = "storm / earthquake change" + (" (storm without measures)" if variant == "without" else "")
                changes.append(row(rule, country, label, np.exp(storm - quake[order])))
                above = {"rule": rule, "country_effects": country, "lb": None, "ub": None}
                above["quantity"] = f"probability storm above earthquake, {variant}"
                changes.append({**above, "median": float((storm > quake[order]).mean())})
            pl.DataFrame(changes, infer_schema_length=None).write_csv(RESULTS / "changes.csv")
            pl.DataFrame(models).write_csv(RESULTS / "models.csv")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(16)
    pl.Config.set_fmt_str_lengths(70)
    for table in (counts, changes, models):
        print(pl.DataFrame(table, infer_schema_length=None), flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
