"""
Parameter recovery (task 2 Dec b, steps 2 and 3): truths from the posterior of the frozen fits, simulated datasets on the
real covariates, the main fit settings, and a summary of every main parameter against its truth.

Models: the size model of the damage specification (candidate i) and the count model (ln GDP per capita linear). New fits
are not saved (only their summaries), and nothing in ``data/idata/main_spec`` or ``_frozen_climate-module-v1`` is written.
"""

import sys
import time

from pathlib import Path

import numpy as np
import polars as pl
import pymc as pm
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prior_predictive"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "main_spec"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hazard_frequency"))

import design as d

from model import build_hazard_model
from run import SAMPLE_KWARGS

from climate_risk.models.frequency import TARGET as COUNTS

tail = d.tail
RESULTS = Path("results/2026-12-02b-prior-recovery")
JOBS = RESULTS / "jobs"
SIZE_FIT = "data/idata/main_spec/size_skewed_by_size_all.nc"
COUNT_FIT = "data/idata/fiscal/frequency_linear_all.nc"
SCALARS = {
    "size": ["country_effect_loc", "country_effect_scale", "year_effect_sd", "sigma", "spread_slope", "skew"],
    "count": ["country_effect_loc", "country_effect_scale", "year_effect_sd", "psi", "alpha"],
    "chance": ["country_effect_loc", "country_effect_scale", "year_effect_sd"],
}
N_SETS = 20


def posterior(path: str) -> xr.Dataset:
    with xr.open_datatree(path) as idata:
        return idata["posterior"].to_dataset().stack(s=("chain", "draw")).load()


def pick_truths(kind: str, n: int = N_SETS) -> list[int]:
    """
    Indices of ``n`` posterior draws spread along one axis of the posterior: the skew (size model; both tails included) or
    the effect of the wettest 5 days (count model), from its 1st to its 99th percentile in equal steps.
    """
    post = posterior(SIZE_FIT if kind == "size" else COUNT_FIT)
    axis = post["skew"].to_numpy() if kind == "size" else post["beta"].sel(feature="rx5day_popmean").to_numpy()
    order = np.argsort(axis)
    return [int(order[round(q * (len(order) - 1))]) for q in np.linspace(0.01, 0.99, n)]


def truth_of(kind: str, index: int) -> dict:
    """One posterior draw as a dict of numpy parameters (the same layout as ``draw_priors``, for one draw)."""
    design = d.damage_design()[0] if kind == "size" else d.counts_design()[0]
    post = posterior(SIZE_FIT if kind == "size" else COUNT_FIT).isel(s=index)
    out = {
        "country_effect": post["country_effect"].sel(ISO=list(design.isos)).to_numpy(),
        "year_effect": post["year_effect"].sel(year=design.years).to_numpy(),
        "beta": post["beta"].sel(feature=design.features).to_numpy(),
    }
    out |= {name: float(post[name]) for name in SCALARS[kind]}
    return out


def simulate_size(rng: np.random.Generator, truth: dict) -> pl.DataFrame:
    """The real panel with the loss of every priced country-year replaced by a draw from the true size model."""
    design, _, priced = d.damage_design()
    eta = truth["country_effect"][design.iso_idx] + truth["year_effect"][design.year_idx] + design.X @ truth["beta"]
    mu = np.maximum(d.softplus(eta), 1e-8)
    spread = truth["sigma"] * np.exp(truth["spread_slope"] * (np.clip(mu, *tail.SPAN) - tail.CENTRE))
    delta = truth["skew"] / np.sqrt(1 + truth["skew"] ** 2)
    z = delta * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(mu.shape)
    loss = np.exp(mu + spread * z)
    column = np.where(priced, loss, design.rows[tail.TARGET].fill_null(0).to_numpy())
    return design.rows.with_columns(pl.Series(tail.TARGET, column))


def simulate_counts(rng: np.random.Generator, truth: dict) -> pl.DataFrame:
    """The real panel with every count replaced by a draw from the true count model."""
    design, _ = d.counts_design()
    eta = truth["country_effect"][design.iso_idx] + truth["year_effect"][design.year_idx] + design.X @ truth["beta"]
    mu = d.count_mean(eta)
    nb = rng.negative_binomial(truth["alpha"], truth["alpha"] / (truth["alpha"] + mu))
    y = np.where(rng.random(mu.shape) < truth["psi"], nb, 0)
    return design.rows.with_columns(pl.Series(COUNTS, y.astype(float)))


def hdi(values: np.ndarray, mass: float = 0.89) -> tuple[float, float]:
    """Shortest interval holding ``mass`` of the draws."""
    ordered = np.sort(values)
    width = int(np.ceil(mass * len(ordered)))
    gaps = ordered[width - 1 :] - ordered[: len(ordered) - width + 1]
    start = int(np.argmin(gaps))
    return float(ordered[start]), float(ordered[start + width - 1])


def fit_size(panel: pl.DataFrame, random_start: bool = False):
    """The main fit of the size model on a simulated panel; ``random_start`` drops the hand-chosen starting values."""
    model = tail.size_model(panel, by_size=True, skewed=True)
    kwargs = {**SAMPLE_KWARGS, **tail.CAREFUL, "tune": tail.SKEWED_TUNE}
    if not random_start:
        start = tail.SKEWED_START | {"spread_slope": -0.09}
        kwargs |= {
            "initvals": start,
            "compile_kwargs": {"jitter_rvs": {v for v in model.free_RVs if v.name not in start}},
        }
    with model:
        return pm.sample(progressbar=False, **kwargs)


def fit_counts(panel: pl.DataFrame):
    model = build_hazard_model(panel, d.LINEAR)
    with model:
        return pm.sample(progressbar=False, **SAMPLE_KWARGS)


def summarise(kind: str, idata, truth: dict, label: dict) -> pl.DataFrame:
    """One row per main parameter: truth, posterior mean and sd, 89% interval, coverage, bias."""
    post = idata["posterior"]
    features = d.DAMAGE if kind in ("size", "chance") else d.LINEAR
    rows = []
    for name in SCALARS[kind]:
        values = post[name].to_numpy().ravel()
        rows.append((name, truth[name], values))
    for k, feature in enumerate(features):
        rows.append((f"beta[{feature}]", float(truth["beta"][k]), post["beta"].sel(feature=feature).to_numpy().ravel()))
    out = []
    for name, true, values in rows:
        low, high = hdi(values)
        out.append(
            {
                **label,
                "parameter": name,
                "truth": true,
                "mean": float(values.mean()),
                "sd": float(values.std()),
                "lb": low,
                "ub": high,
                "covered": bool(low <= true <= high),
                "bias": float(values.mean() - true),
                "width": high - low,
            }
        )
    return pl.DataFrame(out)


def diagnostics(idata) -> dict:
    import arviz as az

    names = [v for v in idata["posterior"].data_vars if v in ("beta", *SCALARS["size"], *SCALARS["count"])]
    summary = az.summary(idata, var_names=names, kind="diagnostics")
    return {
        "divergences": int(np.asarray(idata["sample_stats"]["diverging"]).sum()),
        "max_r_hat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
    }


def timed(function, *args, **kwargs):
    start = time.time()
    result = function(*args, **kwargs)
    return result, time.time() - start
