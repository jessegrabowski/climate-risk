"""
River-sign checks on the flood-only district model (log items 1 to 3, ``results/2026-12-08-fine-flood/river-sign-suggestion-log.md``).

The model, priors and sampler are those of ``space_time.py`` (M2), with the flood-only record of ``space_time_class.py``.
Only the river covariate or the country set changes:

    within9     nine countries, log river distance standardised within each country (item 1)
    pooled6     six countries without the island states (PHL, IDN, TLS), pooled standardisation as in the main fit (item 2)
    within6     the same six countries, standardised within each country (item 3)

Usage: ``pixi run python experiments/spatial_hazard/space_time_river_tests.py within9 pooled6 within6 [--skip-done]``
(``--skip-done`` leaves out variants whose fit file already exists, so a run restarted after a crash continues where it stopped.
Wrap in ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0`` so only this job dies if memory runs out.)
Output: data/idata/spatial_hazard_rivertest_<variant>.nc, results/2026-12-08-fine-flood/c4_river_tests.csv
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

ISLANDS = {"PHL", "IDN", "TLS"}
VARIANTS = {  # name: (leave out islands, standardise within country)
    "within9": (False, True),
    "pooled6": (True, False),
    "within6": (True, True),
}
GROUPS = {  # name: countries (log item 21: mainland against maritime; pooled standardisation as in the main fit)
    "mainland5": ("MMR", "THA", "LAO", "KHM", "VNM"),
    "maritime4": ("IDN", "MYS", "PHL", "TLS"),
}
LEAVE_ONE = {f"no_{iso}": iso for iso in ("PHL", "IDN", "MYS", "VNM", "THA", "MMR", "KHM", "LAO", "TLS")}  # log item 13
RESULTS = Path("results/2026-12-08-fine-flood")


def within_country(values: np.ndarray, iso: np.ndarray) -> np.ndarray:
    """Standardise ``values`` to mean zero and unit standard deviation inside each country."""
    out = np.zeros_like(values, dtype=float)
    for code in np.unique(iso):
        mask = iso == code
        out[mask] = (values[mask] - values[mask].mean()) / values[mask].std()
    return out


def main(names: list[str]) -> None:
    all_isos = tuple(resolve_isos(load_place("sea")))
    rows = []
    skip_done = "--skip-done" in sys.argv
    for name in [n for n in names if not n.startswith("--")]:
        if skip_done and (st.CACHE / "idata" / f"spatial_hazard_rivertest_{name}.nc").exists():
            print(name, "already fitted, skipped", flush=True)
            continue
        if name in GROUPS:
            isos, within = tuple(i for i in all_isos if i in GROUPS[name]), False
        elif name in LEAVE_ONE:
            isos, within = tuple(i for i in all_isos if i != LEAVE_ONE[name]), False
        else:
            leave_out, within = VARIANTS[name]
            isos = tuple(i for i in all_isos if not (leave_out and i in ISLANDS))
        geo = st.build_geography(isos)
        if within:
            geo["river_z"] = within_country(geo["river_z"], geo["atoms"]["iso"].to_numpy())
        rx = st.rx5day_z(geo)
        record = stc.build_record(geo, stc.CLASSES["flood"])
        print(
            name,
            json.dumps({"countries": list(isos), "atoms": len(geo["atoms"]), "events": record["n_events"]}),
            flush=True,
        )
        model = st.build_model(geo, record, rx, river=True, rain=True, year_effect=True)
        began = time.time()
        with model:
            fit = pm.sample(**st.SAMPLE_KWARGS)
        free = az.summary(fit, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
        row = {
            "variant": name,
            "countries": len(isos),
            "events": record["n_events"],
            "seconds": round(time.time() - began),
            "divergences": int(fit.sample_stats["diverging"].sum()),
            "max_r_hat": float(free["r_hat"].max()),
            "min_ess_bulk": float(free["ess_bulk"].min()),
        }
        for term in ("river_slope", "rx5day_slope", "naming_slope"):
            draws = fit.posterior[term].to_numpy().ravel()
            lo, hi = az.hdi(draws, prob=0.89)
            row |= {f"{term}_mean": float(draws.mean()), f"{term}_lb": float(lo), f"{term}_ub": float(hi)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        fit.to_netcdf(st.CACHE / "idata" / f"spatial_hazard_rivertest_{name}.nc")
        table = pd.DataFrame(rows)
        path = RESULTS / (
            "c5_mainland_maritime.csv"
            if name in GROUPS
            else "c6_leave_one_out.csv"
            if name in LEAVE_ONE
            else "c4_river_tests.csv"
        )
        if path.exists():  # keep the variants fitted in earlier runs (a restart or a later run must not overwrite them)
            table = pd.concat([pd.read_csv(path), table]).drop_duplicates("variant", keep="last")
        table.to_csv(path, index=False)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")] or list(VARIANTS))
