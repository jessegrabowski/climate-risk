"""Task 10c sensitivity (reported only, not decisive): floods and dry technological events (no water transport, no marine spills) fitted together, 2000-2012.
Each stream has its own level, naming, level-probability, covariate slopes, country offsets and year walk (as in district_field_k3.build_model). Per country two Gaussian-process (HSGP) fields,
both zero-sum: a SHARED field (where events get named; enters both streams) and a FLOOD-ONLY field (floods only). The flood-only field is scored as a key (population x exp(field), normalised within
country) on the 2013-2018 floods exactly like K3 (district_field_eval machinery). Conservative: the shared field may absorb real flood geography. No tuning: if it does not converge, say so and stop.
Usage (repo root, 5 GB fuse): pixi run python -I experiments/spatial_hazard/district_field_joint.py [--dry]. Output: results/2026-12-10-gp-district-field/JOINT.json, JOINT_field.csv"""

import argparse
import json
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

M, C = 17, 2.0
STREAMS = ("flood", "dry")


def build_joint(geo, records, covars, pop_rel, years):
    atoms = geo["atoms"]
    n_atoms, n_years, n_levels = len(atoms), len(years), len(st.LEVELS)
    country_idx, countries = pd.factorize(atoms["iso"], sort=True)
    n_c = len(countries)
    offsets = np.cumsum([0, *[geo["n_units"][lv] for lv in st.LEVELS[:-1]]])
    center_unit = np.stack([offsets[i] + geo["unit_of_atom"][lv] for i, lv in enumerate(st.LEVELS)])
    pts = atoms.geometry.representative_point()
    lon, lat = pts.x.to_numpy(), pts.y.to_numpy()
    ops = {s: k3.operator(records[s], n_atoms, int(years[0]), n_years) for s in STREAMS}
    with pm.Model() as model:
        def hsgp_field(tag):
            f = pt.zeros(n_atoms)
            for k in range(n_c):
                idx = np.flatnonzero(country_idx == k)
                xy = np.column_stack([lon[idx] * np.cos(np.deg2rad(lat[idx].mean())), lat[idx]])
                side = max(float(np.ptp(xy, axis=0).max()), 1e-6)
                pos = (xy - xy.min(axis=0)) / side
                ls = pm.InverseGamma(f"{tag}_lengthscale_{countries[k]}", alpha=3.0, beta=0.4)
                amp = pm.HalfNormal(f"{tag}_amplitude_{countries[k]}", 1.0)
                gp = pm.gp.HSGP(m=[M, M], c=C, cov_func=amp**2 * pm.gp.cov.Matern32(input_dim=2, ls=ls))
                raw = gp.prior(f"{tag}_raw_{countries[k]}", X=pos)
                f = pt.set_subtensor(f[idx], raw - raw.mean())
            return f

        shared = pm.Deterministic("field_shared", hsgp_field("fieldshared"))
        flood_only = pm.Deterministic("field_flood", hsgp_field("fieldflood"))
        for s in STREAMS:
            naming = pm.math.invlogit(pm.Normal(f"{s}_naming_intercept", 0.0, 1.5) + pm.Normal(f"{s}_naming_slope", 0.0, 1.0) * geo["population_z"])
            level_p = pm.Dirichlet(f"{s}_level_probability", a=np.ones(n_levels))
            intercept = pm.Normal(f"{s}_intercept", mu=np.log(st.PRIOR_EVENT_CENTERS_PER_COUNTRY * n_c / (n_atoms * n_years)), sigma=1.0)
            csd = pm.HalfNormal(f"{s}_country_offset_sd", 0.5)
            cstd = pm.Normal(f"{s}_country_offset_standard", 0.0, 1.0, shape=n_c)
            eta = (intercept + (csd * cstd)[country_idx])[:, None] + pt.zeros((n_atoms, n_years)) + shared[:, None]
            if s == "flood":
                eta = eta + flood_only[:, None]
            for name, values in covars.items():
                eta = eta + pm.Normal(f"{s}_{name}_slope", 0.0, 1.0) * values
            ysd = pm.HalfNormal(f"{s}_year_effect_sd", 0.3)
            step = pm.Normal(f"{s}_year_effect_step", 0.0, 1.0, shape=n_years - 1)
            walk = pt.concatenate([pt.zeros(1), pt.cumsum(ysd * step)])
            recorded = level_p[:, None, None] * (pop_rel[:, None] * pt.exp(eta + walk[None, :]))[None, :, :] * naming[center_unit][:, :, None]
            rate = recorded.sum()
            pm.Poisson(f"{s}_event_count", mu=rate, observed=records[s]["n_events"])
            pm.CustomDist(f"{s}_record_count", ops[s].aggregate_symbolic(recorded.ravel()) / rate, logp=st.counted_logp, observed=records[s]["multiplicity"])
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    saved = pd.read_parquet(k3.FOOT / "sea_atoms_pop.parquet")
    pop = saved["pop2005"].to_numpy().astype(float)
    years = np.arange(2000, 2013)
    cols = np.searchsorted(np.arange(st.FIRST_YEAR, st.LAST_YEAR + 1), years)
    covars = {"rx5day": st.rx5day_z(geo)[:, cols], "tc_share_34kt": v2.tc_share(geo)[:, cols]}
    records = {"flood": k3.build_record(geo, k3.EVENT_SET["K3"], 2000, 2012), "dry": k3.build_record(geo, k3.EVENT_SET["DRY"], 2000, 2012)}
    info = {"run": "JOINT", "flood_events": records["flood"]["n_events"], "dry_events": records["dry"]["n_events"]}
    model = build_joint(geo, records, covars, pop / pop.mean(), years)
    if a.dry:
        print(info, "free parameters:", sum(int(np.size(v)) for v in model.initial_point().values()), flush=True)
        return
    t0 = time.time()
    with model:
        fit = pm.sample(**{**st.SAMPLE_KWARGS, "draws": 1000, "tune": 1000})
    info["seconds"] = round(time.time() - t0)
    info["divergences"] = int(fit.sample_stats["diverging"].sum())
    diag = az.summary(fit, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
    info["max_r_hat"], info["min_ess_bulk"] = float(diag["r_hat"].max()), float(diag["ess_bulk"].min())
    info["worst_r_hat_parameter"] = [str(diag["r_hat"].idxmax()), float(diag["r_hat"].max())]
    fld = [v for v in diag.index if v.startswith("fieldflood_") or v.startswith("fieldshared_")]
    info["max_r_hat_field_parameters"] = float(diag.loc[fld, "r_hat"].max())
    info["converged_rule_v_style"] = bool(info["max_r_hat_field_parameters"] < 1.01 and info["divergences"] == 0)
    atoms = geo["atoms"]
    out = pd.DataFrame({"gid": atoms["gid"].to_numpy(), "iso": atoms["iso"].to_numpy(), "pop2005": pop})
    for name in ("field_flood", "field_shared"):
        f = fit.posterior[name].stack(s=("chain", "draw")).transpose("s", f"{name}_dim_0" if f"{name}_dim_0" in fit.posterior[name].dims else fit.posterior[name].dims[-1]).to_numpy()
        w = pop[None, :] * np.exp(f)
        share = np.empty_like(w)
        for iso in np.unique(atoms["iso"]):
            m_ = atoms["iso"].to_numpy() == iso
            share[:, m_] = w[:, m_] / w[:, m_].sum(1, keepdims=True)
        out[f"{name}_mean"], out[f"{name}_share"] = f.mean(0), share.mean(0)
    out["share_mean"] = out["field_flood_share"]
    out.to_csv(k3.RESULTS / "JOINT_field.csv", index=False)
    (k3.RESULTS / "JOINT.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
