"""
Task 2026-11-27b, part 4 (second half): global temperature with MEASURED recording in place of a year effect.

    EM-DAT count ~ ZINB(mean = softplus(linear) x D),  linear = intercept + country + non-climate + GMST + local hazards
    D = flood recording level of the year (hydro) or earthquake recording level (earthquakes, the placebo),
        relative to 2015-2023, from ``recording_anchor/flood_curves.py`` (separate curves, country effects)

The uncertainty of D is carried: the model is fitted once for each of ``DRAWS`` evenly spaced draws of the recording
posterior and the posteriors are pooled (the counts cannot pull D around, as a free year effect could).

    place   D from the place-matched flood curve (main, as the task asks)
    date    D from the flood curve that uses the same date-only matching rule in every year
    ye      comparison: a shared random-walk year effect in place of D and GMST
Samples: all years (1981-2023) and 1990 onward.

Pass rule: the earthquake GMST slope's 89% interval includes 0 and its mean is under a third of the hydro slope's; the
hydro interval excludes 0; on both samples.

Usage: ``pixi run python experiments/reporting_anchor/anchored.py``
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
import xarray as xr

from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reporting_model"))

from fit import HAZARDS, NON_CLIMATE, build_panel, interval

from climate_risk.data_functions.emdat_processing import load_emdat_events
from climate_risk.models.frequency import MAX_MU, MIN_MU
from climate_risk.models.identification import _prepare, _year_index, recount_events

CACHE = Path("data")
CURVE_FITS = CACHE / "idata" / "flood_recording"
KEPT = CACHE / "idata" / "anchored"
RESULTS = Path("results/2026-11-30-anchored-temperature")
CLASSES = ("hydro", "earthquake")
TARGETS = ["hydrological_disasters", "count_earthquake"]
SOURCE = {"hydro": "flood", "earthquake": "earthquake"}
CURVE_OF = {"place": "separate_country", "date": "separate_country_date"}
DRAWS = 12
SAMPLE_KWARGS = {"chains": 4, "draws": 500, "tune": 1000, "random_seed": 1, "target_accept": 0.95}
LAST_YEAR = 2023


def panel() -> pl.DataFrame:
    base = build_panel()
    base = recount_events(base, load_emdat_events(CACHE), ("Earthquake",), column="count_earthquake")
    return base.with_columns(pl.col("count_earthquake").fill_null(0)).filter(pl.col("year") <= LAST_YEAR)


def recording_draws(version: str) -> tuple[np.ndarray, np.ndarray]:
    """``DRAWS`` draws of D per year and class (draws x years x 2), and the years."""
    with xr.open_datatree(CURVE_FITS / f"{CURVE_OF[version]}.nc") as idata:
        curve = idata["posterior"]["curve"].load()
    years, hazards = curve["year"].to_numpy(), list(curve["hazard"].to_numpy())
    stacked = curve.stack(s=("chain", "draw")).transpose("s", "year", "hazard").to_numpy()
    recent = (years >= 2015) & (years <= 2023)
    level = np.exp(stacked - stacked[:, recent, :].mean(axis=1, keepdims=True))
    picked = level[np.linspace(0, len(level) - 1, DRAWS).round().astype(int)]
    return picked[:, :, [hazards.index(SOURCE[c]) for c in CLASSES]], years


def build_model(data: pd.DataFrame, *, year_effect: bool) -> tuple[pm.Model, list[str]]:
    features = [*NON_CLIMATE, *([] if year_effect else ["gmst"]), *HAZARDS]
    iso_idx, isos = pd.factorize(data["ISO"], sort=True)
    years, year_idx = _year_index(data)
    coords: dict[str, object] = {
        "feature": features,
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
        scale = pm.Data("scale", np.ones((len(data), len(CLASSES))), dims=["obs_id", "disaster"])
        if year_effect:
            sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
            step = pm.Normal("year_effect_step", 0.0, 1.0, shape=len(years) - 1)
            walk = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(sd * step)]), dims="year")
            log_rate = log_rate + walk[year_idx][:, None]
        mu = pt.clip(pt.softplus(log_rate) * scale, MIN_MU, MAX_MU)
        psi = pm.Beta("psi", 1.0, 1.0, dims="disaster")
        alpha = pm.Gamma("alpha", 2.0, 1.0, dims="disaster")
        pm.ZeroInflatedNegativeBinomial(
            "y", psi=psi, mu=mu, alpha=alpha, observed=data[TARGETS].to_numpy(), dims=["obs_id", "disaster"]
        )
    return model, features


def sample(path: Path, model: pm.Model, scale: np.ndarray | None) -> dict:
    """Fit once and keep only what is reported: slope draws, pointwise LOO and diagnostics. Cached in ``path``."""
    if path.exists():
        return dict(np.load(path))
    with model:
        if scale is not None:
            pm.set_data({"scale": scale})
        idata = pm.sample(**SAMPLE_KWARGS, progressbar=False)
        idata = pm.compute_log_likelihood(idata, progressbar=False)
    loo = az.loo(idata, var_name="y", pointwise=True)
    diagnostics = az.summary(idata, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
    kept = {
        "beta": idata["posterior"]["beta"].stack(s=("chain", "draw")).transpose("s", "feature", "disaster").to_numpy(),
        "elpd_i": np.asarray(loo.elpd_i),
        "bad_k": np.array(int((loo.pareto_k > 0.7).sum())),
        "divergences": np.array(int(np.asarray(idata["sample_stats"]["diverging"].values).sum())),
        "r_hat": np.array(float(diagnostics["r_hat"].max())),
    }
    np.savez_compressed(path, **kept)
    del idata
    gc.collect()
    return kept


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    KEPT.mkdir(parents=True, exist_ok=True)
    base = panel()
    needed = [*NON_CLIMATE[:-1], "population", "gmst", *HAZARDS]
    slopes, models, verdicts, comparisons, rows_used = [], [], [], [], []
    draws = {version: recording_draws(version) for version in CURVE_OF}
    for label, first in (("all", 1981), ("from1990", 1990)):
        rows = base.filter(pl.col("year") >= first).drop_nulls(needed)
        data = _prepare(rows, [*NON_CLIMATE, "gmst", *HAZARDS], TARGETS)
        assert len(data) == rows.height
        rows_used.append(
            {
                "sample": label,
                "rows": rows.height,
                "countries": rows["ISO"].n_unique(),
                **{name: float(rows[name].sum()) for name in TARGETS},
                "gmst_sd": float(rows["gmst"].std()),
            }
        )
        pointwise: dict[str, np.ndarray] = {}
        for version in (*CURVE_OF, "ye"):
            model, features = build_model(data, year_effect=version == "ye")
            parts = []
            for k in range(1 if version == "ye" else DRAWS):
                scale = None
                if version != "ye":
                    levels, years = draws[version]
                    scale = levels[k][data["year"].to_numpy().astype(int) - years[0]]
                name = f"{version}_{label}_{k}"
                print(f"== {name}", flush=True)
                parts.append(sample(KEPT / f"{name}.npz", model, scale))
            # Each draw of D is one fit; the pooled predictive density is the average over the draws.
            stacked = np.stack([part["elpd_i"] for part in parts])
            pointwise[version] = (logsumexp(stacked, axis=0) - np.log(len(parts))).ravel()
            beta = np.concatenate([part["beta"] for part in parts])
            models.append(
                {
                    "model": version,
                    "sample": label,
                    "fits": len(parts),
                    "elpd": float(pointwise[version].sum()),
                    "max_pareto_k_rows": max(int(part["bad_k"]) for part in parts),
                    "divergences": sum(int(part["divergences"]) for part in parts),
                    "max_r_hat": max(float(part["r_hat"]) for part in parts),
                }
            )
            by_class: dict[str, dict] = {}
            for term in [*([] if version == "ye" else ["gmst"]), *HAZARDS]:
                for c, disaster in enumerate(CLASSES):
                    values = beta[:, features.index(term), c]
                    low, high = interval(values)
                    between = [float(part["beta"][:, features.index(term), c].mean()) for part in parts]
                    entry = {"mean_per_sd": float(values.mean()), "lb": low, "ub": high}
                    slopes.append(
                        {
                            "model": version,
                            "sample": label,
                            "term": term,
                            "class": disaster,
                            **entry,
                            "sd_of_fit_means": float(np.std(between)),
                        }
                    )
                    if term == "gmst":
                        by_class[disaster] = entry
            if by_class:
                hydro, quake = by_class["hydro"], by_class["earthquake"]
                conditions = {
                    "placebo_includes_0": quake["lb"] <= 0 <= quake["ub"],
                    "placebo_under_third_of_hydro": abs(quake["mean_per_sd"]) < abs(hydro["mean_per_sd"]) / 3,
                    "hydro_excludes_0": not hydro["lb"] <= 0 <= hydro["ub"],
                }
                verdicts.append({"model": version, "sample": label, **conditions, "pass": all(conditions.values())})
            pl.DataFrame(models).write_csv(RESULTS / "models.csv")
            pl.DataFrame(slopes).write_csv(RESULTS / "slopes.csv")
            pl.DataFrame(verdicts).write_csv(RESULTS / "verdict.csv")
            pl.DataFrame(rows_used).write_csv(RESULTS / "rows.csv")
        for version in CURVE_OF:
            # Pointwise over country-year x class cells; class 0 is hydro, class 1 earthquakes.
            gap = pointwise[version] - pointwise["ye"]
            for part, picked in (("both", gap), ("hydro", gap[0::2]), ("earthquake", gap[1::2])):
                comparisons.append(
                    {
                        "model": version,
                        "against": "ye",
                        "sample": label,
                        "class": part,
                        "elpd_difference": float(picked.sum()),
                        "dse": float(np.sqrt(picked.size * picked.var(ddof=1))),
                    }
                )
        pl.DataFrame(comparisons).write_csv(RESULTS / "loo.csv")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(12)
    for table in (slopes, verdicts, comparisons, models, rows_used):
        print(pl.DataFrame(table), flush=True)


if __name__ == "__main__":
    main()
