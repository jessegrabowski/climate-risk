"""
Part 1 of the 10 Dec (b) task: a district-level Gaussian-process (Hilbert-space, HSGP) field and the allocation key K3 = population x exp(field).

Why a new script and not ``climate_risk/models/areal.py``: ``windowed_poisson_elbo`` is a cell-level variational objective (one fitted run per place, count 1 per window,
no year dimension), whereas the task needs EM-DAT floods per district-year with a year effect, detection by record level, time-split training and per-country
fields with full sampling. The 26 Nov model (``space_time_v2.py``, atoms = ADM2 districts, level and detection terms, nutpie sampling) is the base. Nothing in the library is edited.

Model (all 9 South-East Asia countries, ADM2 atoms, years of the training window):
    log intensity(atom, year) = intercept + country offset + [river slope x river z, K1 only] + rx5day slope x rx5day z + cyclone-share slope x tc share
                                + field (one HSGP per country, Matern 3/2, constrained to sum to zero within the country; K3 and placebos only) + year effect (random walk)
    expected recorded rate = level probability x population-relative intensity x naming probability (detection by the population of the named unit, as 26 Nov).
Labels: K3 (flood events, field, no river), K1 (flood events, river term, no field), TECH and GEO (the K3 model fitted on technological or geophysical events; the placebos).
HSGP: m basis functions per axis per country, boundary factor c; defaults m = 17, c = 2 give 289 functions per country, 2,601 in total (the 26 Nov model used 2,500).
The smallest lengthscale resolved is 3.42 c 0.5 / m = 0.20 of each country's longer side.

Usage (repo root): ``pixi run python experiments/spatial_hazard/district_field_k3.py LABEL [--train 2000 2012] [--subsample SEED] [--fold I] [--dry]``
Output: results/2026-12-10-gp-district-field/<run>.json, <run>_field.csv (per-district field and K3 share with 89% range), data/idata/district_field_<run>.nc
"""

import argparse
import json
import sys
import time

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm
import pytensor.tensor as pt

sys.path.insert(0, "experiments/spatial_hazard")
import space_time as st
import space_time_v2 as v2

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data.geo_disasters import load_resolved_units
from climate_risk.data_functions.emdat_processing import event_geography, load_emdat_events
from climate_risk.models.aggregation import Aggregation
from climate_risk.models.identification import GEOPHYSICAL_TYPES

FOOT = Path("data/processed/fine_flood")
RESULTS = Path("results/2026-12-10-gp-district-field")
FLOOD = ["Flood"]
EVENT_SET = {
    "K3": pl.col("Disaster Type").is_in(FLOOD),
    "K1": pl.col("Disaster Type").is_in(FLOOD),
    "TECH": pl.col("Disaster Group") == "Technological",
    "GEO": pl.col("Disaster Type").is_in(list(GEOPHYSICAL_TYPES)),
    # cleaner placebo (task 10c): technological events without water transport and marine spills
    "DRY": (pl.col("Disaster Group") == "Technological") & ~pl.col("Disaster Type").is_in(["Water", "Oil spill", "Chemical spill"]),
}
SEED = 20261210


def build_record(geo: dict, expr: pl.Expr, first: int, last: int, keep: set[str] | None = None) -> dict:
    """Records (distinct level, year, district set) with multiplicity, for events of ``expr`` in [first, last]; ``keep`` restricts to those event ids."""
    isos = list(geo["isos"])
    events = load_emdat_events(st.CACHE).filter(pl.col("ISO").is_in(isos) & expr & pl.col("date").dt.year().is_between(first, last))
    if keep is not None:
        events = events.filter(pl.col("DisNo.").is_in(sorted(keep)))
    resolved = pl.from_pandas(load_resolved_units(isos, st.CACHE)).select(
        pl.col("DisNo."), pl.col("gid"), pl.col("name"), pl.col("admin_level").cast(pl.Int8), pl.col("geocoding_q").cast(pl.Int8), pl.col("overlap")
    )
    geography = event_geography(events, resolved=resolved)
    meta = {r["DisNo."]: (r["ISO"], r["year"]) for r in events.select("DisNo.", "ISO", pl.col("date").dt.year().alias("year")).iter_rows(named=True)}
    atoms = geo["atoms"]
    atoms_of_adm1 = {gid: np.flatnonzero(atoms["parent"].to_numpy() == gid) for gid in geo["adm1"]["gid"]}
    atoms_of_country = {iso: np.flatnonzero(atoms["iso"].to_numpy() == iso) for iso in isos}
    index = geo["unit_index"]
    keys: dict[tuple, int] = {}
    unions: dict[tuple, np.ndarray] = {}
    ids: dict[tuple, list[str]] = {}
    for (disno,), rows in geography.group_by("DisNo.", maintain_order=True):
        iso, year = meta[disno]
        named: dict[str, list[str]] = {}
        for admin, gid in rows.filter(pl.col("gid").is_not_null()).select("admin_level", "gid").iter_rows():
            if admin in st.LEVEL_OF_ADMIN and gid in index[st.LEVEL_OF_ADMIN[admin]].index:
                named.setdefault(st.LEVEL_OF_ADMIN[admin], []).append(gid)
        if "ADM1" in named:
            parts = [atoms_of_adm1[g] for g in named["ADM1"]] + [index["ADM2"].loc[named.get("ADM2", [])].to_numpy()]
            level, found = "ADM1", np.unique(np.concatenate(parts))
        elif "ADM2" in named:
            level, found = "ADM2", np.unique(index["ADM2"].loc[named["ADM2"]].to_numpy())
        else:
            level, found = "ADM0", atoms_of_country[iso]
        key = (level, year, tuple(found.tolist()))
        keys[key] = keys.get(key, 0) + 1
        unions[key] = found
        ids.setdefault(key, []).append(disno)
    ordered = list(keys)
    return {"keys": ordered, "multiplicity": np.array([keys[k] for k in ordered]), "unions": [unions[k] for k in ordered], "ids": [ids[k] for k in ordered], "n_events": int(sum(keys.values()))}


def operator(record: dict, n_atoms: int, first: int, n_years: int) -> Aggregation:
    rows, cols = [], []
    for k, (level, year, _) in enumerate(record["keys"]):
        u = record["unions"][k]
        rows.append(np.full(len(u), k))
        cols.append(st.LEVELS.index(level) * n_atoms * n_years + u * n_years + (year - first))
    r = np.concatenate(rows)
    return Aggregation(units=tuple(f"record {k}" for k in range(len(record["keys"]))), rows=r, columns=np.concatenate(cols), weights=np.ones(len(r)), n_cells=len(st.LEVELS) * n_atoms * n_years)


def build_model(geo, record, covars, pop_rel, years, *, field: bool, m: int, c: float) -> pm.Model:
    atoms = geo["atoms"]
    n_atoms, n_years, n_levels = len(atoms), len(years), len(st.LEVELS)
    country_idx, countries = pd.factorize(atoms["iso"], sort=True)
    n_countries = len(countries)
    offsets = np.cumsum([0, *[geo["n_units"][lv] for lv in st.LEVELS[:-1]]])
    center_unit = np.stack([offsets[i] + geo["unit_of_atom"][lv] for i, lv in enumerate(st.LEVELS)])
    pts = atoms.geometry.representative_point()
    lon, lat = pts.x.to_numpy(), pts.y.to_numpy()
    op = operator(record, n_atoms, int(years[0]), n_years)
    coords = {"atom": np.arange(n_atoms), "year": years, "unit": np.arange(sum(geo["n_units"].values())), "level": list(st.LEVELS), "country": np.arange(n_countries), "rec": op.units}
    with pm.Model(coords=coords) as model:
        naming_intercept = pm.Normal("naming_intercept", 0.0, 1.5)
        naming_slope = pm.Normal("naming_slope", 0.0, 1.0)
        naming = pm.math.invlogit(naming_intercept + naming_slope * geo["population_z"])
        level_probability = pm.Dirichlet("level_probability", a=np.ones(n_levels), dims="level")
        intercept = pm.Normal("intercept", mu=np.log(st.PRIOR_EVENT_CENTERS_PER_COUNTRY * n_countries / (n_atoms * n_years)), sigma=1.0)
        country_sd = pm.HalfNormal("country_offset_sd", 0.5)
        country_std = pm.Normal("country_offset_standard", 0.0, 1.0, dims="country")
        eta = (intercept + (country_sd * country_std)[country_idx])[:, None] + pt.zeros((n_atoms, n_years))
        if field:
            f = pt.zeros(n_atoms)
            for k in range(n_countries):
                idx = np.flatnonzero(country_idx == k)
                xy = np.column_stack([lon[idx] * np.cos(np.deg2rad(lat[idx].mean())), lat[idx]])
                side = max(float(np.ptp(xy, axis=0).max()), 1e-6)
                pos = (xy - xy.min(axis=0)) / side
                ls = pm.InverseGamma(f"field_lengthscale_{countries[k]}", alpha=3.0, beta=0.4)
                amp = pm.HalfNormal(f"field_amplitude_{countries[k]}", 1.0)
                gp = pm.gp.HSGP(m=[m, m], c=c, cov_func=amp**2 * pm.gp.cov.Matern32(input_dim=2, ls=ls))
                raw = gp.prior(f"field_raw_{countries[k]}", X=pos)
                f = pt.set_subtensor(f[idx], raw - raw.mean())  # sum to zero within the country
            pm.Deterministic("field", f, dims="atom")
            eta = eta + f[:, None]
        for name, values in covars.items():
            eta = eta + pm.Normal(f"{name}_slope", 0.0, 1.0) * values
        year_sd = pm.HalfNormal("year_effect_sd", 0.3)
        step = pm.Normal("year_effect_step", 0.0, 1.0, shape=n_years - 1)
        walk = pt.concatenate([pt.zeros(1), pt.cumsum(year_sd * step)])
        intensity = pop_rel[:, None] * pt.exp(eta + walk[None, :])
        recorded = level_probability[:, None, None] * intensity[None, :, :] * naming[center_unit][:, :, None]
        rate = recorded.sum()
        pm.Poisson("event_count", mu=rate, observed=record["n_events"])
        pm.CustomDist("record_count", op.aggregate_symbolic(recorded.ravel()) / rate, logp=st.counted_logp, observed=record["multiplicity"], dims="rec")
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label", choices=list(EVENT_SET))
    ap.add_argument("--train", nargs=2, type=int, default=[2000, 2012])
    ap.add_argument("--subsample", type=int, default=None, help="seed: keep a random 80%% of the training events")
    ap.add_argument("--fold", type=int, default=None, help="event fold 0-4: train on the events outside the fold over 2000-2018 (--train is ignored)")
    ap.add_argument("--m", type=int, default=17)
    ap.add_argument("--c", type=float, default=2.0)
    ap.add_argument("--draws", type=int, default=1000, help="draws and tuning steps per chain (default 1000 each); other values mark the run name")
    ap.add_argument("--repeat", action="store_true", help="repeat of a finished run with identical settings (writes <run>_repeat); records the worst-mixing parameter names")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    first, last = (2000, 2018) if a.fold is not None else a.train
    run = a.label + (f"_fold{a.fold}" if a.fold is not None else "") + (f"_sub{a.subsample}" if a.subsample is not None else "") + (f"_{first}-{last}" if (first, last) != (2000, 2012) else "") + (f"_d{a.draws}" if a.draws != 1000 else "") + ("_repeat" if a.repeat else "")
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    saved = pd.read_parquet(FOOT / "sea_atoms_pop.parquet")
    assert (saved["gid"].to_numpy() == geo["atoms"]["gid"].to_numpy()).all(), "atom order differs from the district fits"
    pop = saved["pop2005"].to_numpy().astype(float)
    pop_rel = pop / pop.mean()
    all_years = np.arange(st.FIRST_YEAR, st.LAST_YEAR + 1)
    years = np.arange(first, last + 1)
    cols = np.searchsorted(all_years, years)
    covars = {"rx5day": st.rx5day_z(geo)[:, cols], "tc_share_34kt": v2.tc_share(geo)[:, cols]}
    if a.label == "K1":
        covars["river"] = geo["river_z"][:, None] + np.zeros((1, len(years)))
    keep = None
    full = build_record(geo, EVENT_SET[a.label], first, last)
    all_ids = sorted({d for ids in full["ids"] for d in ids})
    rng = np.random.default_rng(SEED + (a.subsample or 0))
    if a.fold is not None:
        order = rng.permutation(len(all_ids))  # fixed seed: the same folds for every label
        fold_of = {all_ids[i]: j % 5 for j, i in enumerate(order)}
        keep = {d for d in all_ids if fold_of[d] != a.fold}
    elif a.subsample is not None:
        keep = set(rng.choice(all_ids, size=int(0.8 * len(all_ids)), replace=False).tolist())
    record = build_record(geo, EVENT_SET[a.label], first, last, keep) if keep is not None else full
    info = {"run": run, "label": a.label, "train": [first, last], "events_total": full["n_events"], "events_used": record["n_events"], "records": len(record["keys"]), "atoms": len(geo["atoms"]), "m": a.m, "c": a.c,
            "field": a.label != "K1", "smallest_resolved_lengthscale_of_side": 3.42 * a.c * 0.5 / a.m}
    print(json.dumps(info), flush=True)
    model = build_model(geo, record, covars, pop_rel, years, field=a.label != "K1", m=a.m, c=a.c)
    if a.dry:
        print("free parameters:", sum(int(np.size(v)) for v in model.initial_point().values()), "logp at start:", model.point_logps(), flush=True)
        return
    t0 = time.time()
    with model:
        fit = pm.sample(**{**st.SAMPLE_KWARGS, "draws": a.draws, "tune": a.draws})
    info["seconds"] = round(time.time() - t0)
    info["divergences"] = int(fit.sample_stats["diverging"].sum())
    diag = az.summary(fit, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
    info["max_r_hat"], info["min_ess_bulk"] = float(diag["r_hat"].max()), float(diag["ess_bulk"].min())
    info["worst_r_hat_parameter"] = [str(diag["r_hat"].idxmax()), float(diag["r_hat"].max())]
    info["worst_ess_bulk_parameter"] = [str(diag["ess_bulk"].idxmin()), float(diag["ess_bulk"].min())]
    fld = [v for v in diag.index if v.startswith("field_")]
    info["max_r_hat_field_parameters"] = float(diag.loc[fld, "r_hat"].max()) if fld else None
    for term in [v.name for v in model.free_RVs if v.name.endswith("_slope")]:
        d = fit.posterior[term].to_numpy().ravel()
        info[term] = {"mean": float(d.mean()), "hdi89": [float(x) for x in az.hdi(d, prob=0.89)]}
    atoms = geo["atoms"]
    out = pd.DataFrame({"gid": atoms["gid"].to_numpy(), "iso": atoms["iso"].to_numpy(), "pop2005": pop})
    if a.label != "K1":
        f = fit.posterior["field"].stack(s=("chain", "draw")).transpose("s", "atom").to_numpy()  # draws x atoms
        w = pop[None, :] * np.exp(f)
        share = np.empty_like(w)
        for iso in np.unique(atoms["iso"]):
            m_ = (atoms["iso"].to_numpy() == iso)
            share[:, m_] = w[:, m_] / w[:, m_].sum(1, keepdims=True)
        out["field_mean"], out["share_mean"] = f.mean(0), share.mean(0)
        out["share_lo89"], out["share_hi89"] = np.quantile(share, 0.055, axis=0), np.quantile(share, 0.945, axis=0)
    else:
        out["river_slope_mean"] = float(fit.posterior["river_slope"].mean())
    out.to_csv(RESULTS / f"{run}_field.csv", index=False)
    info["posterior_saved"] = False
    try:  # posterior only, float32, no log-likelihood, under data/ (not results/); a failure must not lose the csv, and is recorded in the json
        post_dir = Path("data/processed/gp_district_field")
        post_dir.mkdir(parents=True, exist_ok=True)
        post = fit.posterior.to_dataset() if hasattr(fit.posterior, "to_dataset") else fit.posterior
        post.astype("float32").to_netcdf(post_dir / f"{run}_posterior.nc")
        info["posterior_saved"] = (post_dir / f"{run}_posterior.nc").exists()
    except Exception as err:  # noqa: BLE001
        print("WARNING: posterior not saved:", repr(err), flush=True)
        info["posterior_error"] = repr(err)[:300]
    (RESULTS / f"{run}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
