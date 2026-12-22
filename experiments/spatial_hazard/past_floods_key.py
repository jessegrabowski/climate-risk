"""
Past-floods district key (task 21 Dec c): key = population x exp(strength_c x pattern_c), pattern_c learned from placed EM-DAT floods.

Same model as district_field_k3.py (records, naming, year effect, rainfall and cyclone terms, one smooth pattern per country), with one change: each country's pattern has
unit size and is multiplied by one strength; strengths share a common scale and are shrunk towards 0 (strength_c = scale x |z_c|, scale ~ half-normal(0.7)). The strength IS the
pattern's size, so no second multiplier is needed (it could not be told apart from the size). Years up to 2023: the place file ends there.

Usage (repo root): pixi run python -u experiments/spatial_hazard/past_floods_key.py RUN --train 2000 2023 [--seed 1] [--sim 1..5]
Output: results/2026-12-21-past-floods-key/<run>.json and <run>_field.csv; draws in data/processed/past_floods_key/<run>.zarr (written while sampling).
"""

import argparse
import json
import shutil
import sys
import time

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

sys.path.insert(0, "experiments/spatial_hazard")
import district_field_k3 as k3
import space_time as st
import space_time_v2 as v2

from climate_risk.config.registry import load_place, resolve_isos

RESULTS = Path("results/2026-12-21-past-floods-key")
DRAWS = Path("data/processed/past_floods_key")


def build_model(geo, record, covars, pop_rel, years, *, m: int = 17, c: float = 2.0) -> pm.Model:
    atoms = geo["atoms"]
    n_atoms, n_years, n_levels = len(atoms), len(years), len(st.LEVELS)
    country_idx, countries = pd.factorize(atoms["iso"], sort=True)
    n_c = len(countries)
    offsets = np.cumsum([0, *[geo["n_units"][lv] for lv in st.LEVELS[:-1]]])
    center_unit = np.stack([offsets[i] + geo["unit_of_atom"][lv] for i, lv in enumerate(st.LEVELS)])
    pts = atoms.geometry.representative_point()
    lon, lat = pts.x.to_numpy(), pts.y.to_numpy()
    op = k3.operator(record, n_atoms, int(years[0]), n_years)
    with pm.Model(
        coords={"atom": np.arange(n_atoms), "country": countries, "level": list(st.LEVELS), "rec": op.units}
    ) as model:
        naming = pm.math.invlogit(
            pm.Normal("naming_intercept", 0.0, 1.5) + pm.Normal("naming_slope", 0.0, 1.0) * geo["population_z"]
        )
        level_probability = pm.Dirichlet("level_probability", a=np.ones(n_levels), dims="level")
        intercept = pm.Normal(
            "intercept", mu=np.log(st.PRIOR_EVENT_CENTERS_PER_COUNTRY * n_c / (n_atoms * n_years)), sigma=1.0
        )
        eta = (
            intercept
            + (
                pm.HalfNormal("country_offset_sd", 0.5) * pm.Normal("country_offset_standard", 0.0, 1.0, dims="country")
            )[country_idx]
        )[:, None] + pt.zeros((n_atoms, n_years))
        scale = pm.HalfNormal("strength_scale", 0.7)
        strength = pm.Deterministic(
            "strength", scale * pm.HalfNormal("strength_z", 1.0, dims="country"), dims="country"
        )
        f = pt.zeros(n_atoms)
        for k in range(n_c):
            idx = np.flatnonzero(country_idx == k)
            xy = np.column_stack([lon[idx] * np.cos(np.deg2rad(lat[idx].mean())), lat[idx]])
            pos = (xy - xy.min(axis=0)) / max(float(np.ptp(xy, axis=0).max()), 1e-6)
            ls = pm.InverseGamma(f"field_lengthscale_{countries[k]}", alpha=3.0, beta=0.4)
            raw = pm.gp.HSGP(m=[m, m], c=c, cov_func=pm.gp.cov.Matern32(input_dim=2, ls=ls)).prior(
                f"field_raw_{countries[k]}", X=pos
            )
            f = pt.set_subtensor(f[idx], strength[k] * (raw - raw.mean()))  # sum to zero within the country
        pm.Deterministic("field", f, dims="atom")
        eta = eta + f[:, None]
        for name, values in covars.items():
            eta = eta + pm.Normal(f"{name}_slope", 0.0, 1.0) * values
        step = pm.Normal("year_effect_step", 0.0, 1.0, shape=n_years - 1)
        walk = pt.concatenate([pt.zeros(1), pt.cumsum(pm.HalfNormal("year_effect_sd", 0.3) * step)])
        recorded = (
            level_probability[:, None, None]
            * (pop_rel[:, None] * pt.exp(eta + walk[None, :]))[None, :, :]
            * naming[center_unit][:, :, None]
        )
        rate = recorded.sum()
        pm.Poisson("event_count", mu=rate, observed=record["n_events"])
        pm.CustomDist(
            "record_count",
            op.aggregate_symbolic(recorded.ravel()) / rate,
            logp=st.counted_logp,
            observed=record["multiplicity"],
            dims="rec",
        )
    return model


def inputs(first: int, last: int):
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    saved = pd.read_parquet(k3.FOOT / "sea_atoms_pop.parquet")
    assert (saved["gid"].to_numpy() == geo["atoms"]["gid"].to_numpy()).all()
    pop = saved["pop2005"].to_numpy().astype(float)
    years = np.arange(first, last + 1)
    cols = np.searchsorted(np.arange(st.FIRST_YEAR, st.LAST_YEAR + 1), years)
    return geo, pop, years, {"rx5day": st.rx5day_z(geo)[:, cols], "tc_share_34kt": v2.tc_share(geo)[:, cols]}


def grade(x) -> str:
    """Good-enough rule 2 for one reported quantity, draws as (chain, draw)."""
    r, e = float(az.rhat(x)), float(az.ess(x))
    lo, hi = np.quantile(x, [0.055, 0.945])
    near = np.abs(np.median(x, 1) - np.median(x)).max() <= 0.25 * (hi - lo)
    return "clean" if r <= 1.01 and e >= 400 and near else "usable" if r <= 1.05 and e >= 100 and near else "not read"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--train", nargs=2, type=int, default=[2000, 2023])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument(
        "--sim", type=int, default=0, help="simulated set 1-5 (past_floods_sim.py) in place of the real floods"
    )
    a = ap.parse_args()
    import nutpie

    RESULTS.mkdir(parents=True, exist_ok=True)
    geo, pop, years, covars = inputs(*a.train)
    if a.sim:
        import past_floods_sim as ps

        record = ps.simulated(geo, pop, a.sim)[0](*a.train)
    else:
        record = k3.build_record(geo, k3.EVENT_SET["K3"], *a.train)
    iso = geo["atoms"]["iso"].to_numpy()
    info = dict(
        run=a.run, train=a.train, sim=a.sim, seed=a.seed, events=record["n_events"], records=len(record["keys"])
    )
    print(json.dumps(info), flush=True)
    model = build_model(geo, record, covars, pop / pop.mean(), years)
    store = (DRAWS / f"{a.run}.zarr").resolve()
    shutil.rmtree(store, ignore_errors=True)
    store.mkdir(parents=True)
    names = [v.name for v in model.free_RVs] + ["strength", "field"]
    t0 = time.time()
    compiled = nutpie.compile_pymc_model(model, backend="numba", var_names=names)
    fit = nutpie.sample(
        compiled,
        chains=4,
        cores=4,
        tune=a.draws,
        draws=a.draws,
        seed=a.seed,
        target_accept=0.9,
        save_warmup=False,
        progress_bar=False,
        zarr_store=nutpie.zarr_store.LocalStore(str(store)),
    )
    info["seconds"] = round(time.time() - t0)
    post = fit.posterior.to_dataset() if hasattr(fit.posterior, "to_dataset") else fit.posterior
    info["divergences"] = int(fit.sample_stats["diverging"].sum())
    f = post["field"].transpose("chain", "draw", "atom").to_numpy().astype("float32")
    out = pd.DataFrame({"gid": geo["atoms"]["gid"].to_numpy(), "iso": iso, "pop2005": pop})
    share = np.empty_like(f)
    info["pattern_sd"], info["pattern_sd_level"], info["strength"] = {}, {}, {}
    for _c, name in enumerate(sorted(set(iso))):
        i = iso == name
        w = pop[i] * np.exp(f[..., i])
        share[..., i] = w / w.sum(-1, keepdims=True)
        sd = f[..., i].std(-1)
        info["pattern_sd"][name] = [round(float(x), 3) for x in np.quantile(sd, [0.05, 0.5, 0.95])]
        info["pattern_sd_level"][name] = grade(sd)
    ls = np.log(share)
    out["field_mean"], out["share_mean"] = f.mean((0, 1)), share.mean((0, 1))
    out["share_lo89"], out["share_hi89"] = np.quantile(share.reshape(-1, len(iso)), [0.055, 0.945], axis=0)
    out["level"] = [grade(ls[..., j].astype(float)) for j in range(len(iso))]
    info["district_levels"] = out["level"].value_counts(normalize=True).round(3).to_dict()
    d = az.summary(post, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
    info["max_rhat"], info["worst"], info["min_ess"] = (
        float(d["r_hat"].max()),
        str(d["r_hat"].idxmax()),
        float(d["ess_bulk"].min()),
    )
    for k in ("strength_scale", "naming_slope", "rx5day_slope", "tc_share_34kt_slope"):
        info[k] = [round(float(x), 3) for x in np.quantile(post[k], [0.05, 0.5, 0.95])]
    out.to_csv(RESULTS / f"{a.run}_field.csv", index=False)
    (RESULTS / f"{a.run}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
