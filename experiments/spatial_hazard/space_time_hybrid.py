"""
Hybrid split (log item 21, open part; plan ``results/2026-12-08-fine-flood/plan-hybrid-split-vnm-mys-2026-12-09.md``).

One flood-only M2 fit for the nine countries in which the river slope has one value per physical group (everything else pooled as in the
main fit), so events that name units spanning two groups stay linked (separate fits per group would cut them):
    0 mainland: MMR, THA, LAO, KHM and Vietnamese upland districts
    1 maritime: IDN, PHL, TLS and Malaysian Borneo (centroid longitude > 105)
    2 Vietnamese delta/coastal districts (median elevation < 15 m, or coast < 20 km and elevation < 60 m; ``vnm_district_class.parquet``)
    3 Malaysian peninsula (centroid longitude < 105)
Usage: ``systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 pixi run python experiments/spatial_hazard/space_time_hybrid.py``
Output: data/idata/spatial_hazard_hybrid.nc, results/2026-12-08-fine-flood/c7_hybrid_split.csv
"""

import json
import sys
import time

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import space_time as st
import space_time_class as stc

from climate_risk.config.registry import load_place, resolve_isos

NAMES = ["mainland", "maritime", "VNM delta/coastal", "MYS peninsula"]
RESULTS = Path("results/2026-12-08-fine-flood")


def groups(atoms: pd.DataFrame) -> np.ndarray:
    iso = atoms["iso"].to_numpy()
    group = np.where(np.isin(iso, ["IDN", "PHL", "TLS"]), 1, 0)
    centroid_lon = atoms.geometry.centroid.x.to_numpy()
    group = np.where((iso == "MYS") & (centroid_lon < 105), 3, np.where(iso == "MYS", 1, group))
    delta = set(pd.read_parquet("data/processed/fine_flood/vnm_district_class.parquet").query("delta_coastal")["gid"])
    return np.where((iso == "VNM") & atoms["gid"].isin(delta).to_numpy(), 2, group)


def main() -> None:
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    group = groups(geo["atoms"])
    print("atoms per group", dict(zip(NAMES, np.bincount(group, minlength=4).tolist())), flush=True)
    rx = st.rx5day_z(geo)
    record = stc.build_record(geo, stc.CLASSES["flood"])
    print(json.dumps({"atoms": len(geo["atoms"]), "events": record["n_events"]}), flush=True)
    model = st.build_model(geo, record, rx, river=True, rain=True, year_effect=True, river_group=group)
    began = time.time()
    with model:
        fit = pm.sample(**st.SAMPLE_KWARGS)
    free = az.summary(fit, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
    rows = []
    slope = fit.posterior["river_slope"].to_numpy().reshape(-1, 4)
    for k, name in enumerate(NAMES):
        lo, hi = az.hdi(slope[:, k], prob=0.89)
        rows.append(
            {
                "group": name,
                "atoms": int((group == k).sum()),
                "river_slope_mean": float(slope[:, k].mean()),
                "lb": float(lo),
                "ub": float(hi),
            }
        )
    for term in ("rx5day_slope", "naming_slope"):
        d = fit.posterior[term].to_numpy().ravel()
        lo, hi = az.hdi(d, prob=0.89)
        rows.append({"group": term, "atoms": 0, "river_slope_mean": float(d.mean()), "lb": float(lo), "ub": float(hi)})
    out = pd.DataFrame(rows).assign(
        seconds=round(time.time() - began),
        divergences=int(fit.sample_stats["diverging"].sum()),
        max_r_hat=float(free["r_hat"].max()),
        events=record["n_events"],
    )
    out.to_csv(RESULTS / "c7_hybrid_split.csv", index=False)
    print(out.round(3).to_string(), flush=True)
    fit.to_netcdf(st.CACHE / "idata" / "spatial_hazard_hybrid.nc")


if __name__ == "__main__":
    main()
