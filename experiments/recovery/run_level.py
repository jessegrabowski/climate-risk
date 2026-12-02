"""
One recovery set of the loss-level exercise (task 2 Dec c, step 2), spec v2.

Truth: draw ``k`` of 20 spread from the 1st to the 99th percentile of the skew (size), of the wettest-5-days slope (counts and
chance) in the posteriors of the spec-v2 count and size fits and the frozen chance fit (version b, unchanged in v2). On the
real covariates it simulates counts, the chance of a priced loss for every country-year, and the size of each priced loss,
refits all three models with the main settings, saves the fits to ``data/idata/recovery-v2/`` and writes, to
``results/2026-12-02c-priors-baseline/jobs/``, the parameter summaries, fit diagnostics and the levels (true and refit).

Usage: ``pixi run python experiments/recovery/run_level.py k [k ...]``
"""

import sys
import time

from pathlib import Path

import numpy as np
import polars as pl
import pymc as pm
import xarray as xr

from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import design as d
import levels
import spec_v2

from run import SAMPLE_KWARGS

JOBS = Path("results/2026-12-02c-priors-baseline/jobs")
SIZE_FIT = spec_v2.FITS / "size_skewed_by_size_all.nc"
COUNT_FIT = spec_v2.FITS / "frequency_linear_all.nc"
CHANCE_FIT = Path("data/idata/main_spec/all_occurrence_b.nc")
SCALARS = {"size": levels.SIZE_SCALARS, "count": ("psi", "alpha"), "chance": ()}
EXTRA = {
    "size": ("country_effect_loc", "country_effect_scale", "year_effect_sd", "sigma", "spread_slope", "skew"),
    "count": ("country_effect_loc", "country_effect_scale", "year_effect_sd", "psi", "alpha"),
    "chance": ("country_effect_loc", "country_effect_scale", "year_effect_sd"),
}


def posterior_of(path: Path) -> xr.Dataset:
    with xr.open_datatree(path) as idata:
        return idata["posterior"].to_dataset().load()


def truth_at(posterior: xr.Dataset, index: int, design: d.Design, kind: str) -> dict:
    """The ``common.truth_of`` layout for one posterior draw of ``kind``."""
    post = posterior.stack(s=("chain", "draw")).isel(s=index)
    out = {
        "country_effect": post["country_effect"].sel(ISO=list(design.isos)).to_numpy(),
        "year_effect": post["year_effect"].sel(year=design.years).to_numpy(),
        "beta": post["beta"].sel(feature=design.features).to_numpy(),
    }
    return out | {name: float(post[name]) for name in EXTRA[kind]}


def simulate_damage(rng: np.random.Generator, size: dict, chance: dict):
    """The real panel with a simulated priced/unpriced outcome in every row and the loss of each priced row."""
    design, _, _ = d.damage_design()

    def linear(truth):
        return (
            truth["country_effect"][design.iso_idx] + truth["year_effect"][design.year_idx] + design.X @ truth["beta"]
        )

    happened = rng.random(design.X.shape[0]) < expit(linear(chance))
    mu = np.maximum(d.softplus(linear(size)), 1e-8)
    spread = size["sigma"] * np.exp(size["spread_slope"] * (np.clip(mu, *d.tail.SPAN) - d.tail.CENTRE))
    delta = size["skew"] / np.sqrt(1 + size["skew"] ** 2)
    z = delta * np.abs(rng.standard_normal(mu.shape)) + np.sqrt(1 - delta**2) * rng.standard_normal(mu.shape)
    loss = np.where(happened, np.exp(mu + spread * z), 0.0)
    rows = design.rows.with_columns(pl.Series(d.tail.TARGET, loss), pl.Series("priced", happened))
    return rows, happened


def fit_chance(rows: pl.DataFrame, outcome: np.ndarray):
    model = d.unpriced.occurrence_model(rows, outcome.astype(int), rows)
    with model:
        return pm.sample(progressbar=False, **SAMPLE_KWARGS)


def save(idata, name: str) -> None:
    spec_v2.RECOVERY.mkdir(parents=True, exist_ok=True)
    idata.to_netcdf(spec_v2.RECOVERY / f"{name}.nc")


def run(k: int) -> None:
    JOBS.mkdir(parents=True, exist_ok=True)
    done = JOBS / f"lvl_{k}_levels.csv"
    if done.exists():
        return
    started = time.time()
    size_post, count_post, chance_post = (posterior_of(p) for p in (SIZE_FIT, COUNT_FIT, CHANCE_FIT))
    count_design, _ = d.counts_design()
    design, _, _ = d.damage_design()
    picks = {
        "size": levels.pick_indices(size_post, "skew", None, common.N_SETS)[k],
        "count": levels.pick_indices(count_post, "beta", "rx5day_popmean", common.N_SETS)[k],
        "chance": levels.pick_indices(chance_post, "beta", "rx5day_popmean", common.N_SETS)[k],
    }
    truth = {
        "size": truth_at(size_post, picks["size"], design, "size"),
        "count": truth_at(count_post, picks["count"], count_design, "count"),
        "chance": truth_at(chance_post, picks["chance"], design, "chance"),
    }
    rng = np.random.default_rng(3000 + k)
    counts_panel = common.simulate_counts(rng, truth["count"])
    damage_rows, happened = simulate_damage(rng, truth["size"], truth["chance"])

    true_levels = levels.levels(
        levels.from_truth(truth["size"], levels.SIZE_SCALARS),
        levels.from_truth(truth["chance"], ()),
        design,
        region_years=100_000,
    )
    levels.pl_rows(true_levels, set=k, kind="true").write_csv(JOBS / f"lvl_{k}_true.csv")

    fits, tables, diagnostics = {}, [], []
    for kind in ("count", "chance", "size"):
        tick = time.time()
        if kind == "count":
            model = spec_v2.counts_model(counts_panel)
            with model:
                idata = pm.sample(progressbar=False, **SAMPLE_KWARGS)
            this_design = count_design
        elif kind == "chance":
            idata = fit_chance(damage_rows, happened)
            this_design = design
        else:
            model = spec_v2.size_model(damage_rows)
            with model:
                idata = pm.sample(progressbar=False, **spec_v2.size_kwargs(model))
            this_design = design
        save(idata, f"{kind}_{k}")
        common.SCALARS[kind] = list(EXTRA[kind])
        tables.append(common.summarise(kind, idata, truth[kind], {"set": k, "model": kind}))
        diagnostics.append({"set": k, "model": kind, **common.diagnostics(idata), "seconds": time.time() - tick})
        fits[kind] = levels.draws_from(idata["posterior"].to_dataset(), this_design, SCALARS[kind], levels.DRAWS)
        del idata
    pl.concat(tables).write_csv(JOBS / f"lvl_{k}_params.csv")
    pl.DataFrame(diagnostics).write_csv(JOBS / f"lvl_{k}_fits.csv")
    refit = levels.levels(fits["size"], fits["chance"], design)
    levels.pl_rows(refit, set=k, kind="refit", seconds=time.time() - started).write_csv(done)
    print("done set", k, diagnostics, flush=True)


if __name__ == "__main__":
    for number in sys.argv[1:]:
        run(int(number))
