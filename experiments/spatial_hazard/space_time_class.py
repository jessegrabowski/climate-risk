"""
District model (M2: river + rx5day + year effect) refitted on a chosen set of disaster types, nine SEA countries.

Why: the allocation chain needs the flood hazard (floods only) and the hydro hazard that matches the damage model's
target (floods + storms + wet mass movements). ``space_time.py`` builds its record from every class in
``DISASTER_CLASSES`` (also drought, heat, wildfire), so its fits are neither. This is a copy of that script's record
builder with the types as an argument; the model, priors and sampler are imported unchanged from ``space_time.py``.

    hydro   Flood, Storm, Mass movement (wet)
    flood   Flood

Usage: ``pixi run python experiments/spatial_hazard/space_time_class.py hydro flood``
Output: data/idata/spatial_hazard_sea_<class>_M2.nc, results/2026-12-08-fine-flood/c3_classes.csv and _size.json,
data/processed/fine_flood/sea_atoms.parquet (atom order of the fits)
"""

import json
import sys
import time

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import polars as pl
import pymc as pm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import space_time as st

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data.geo_disasters import load_resolved_units
from climate_risk.data_functions.emdat_processing import event_geography, load_emdat_events

CLASSES = {
    "hydro": ["Flood", "Storm", "Mass movement (wet)"],
    "flood": ["Flood"],
}
RESULTS = Path("results/2026-12-08-fine-flood")


def build_record(geo: dict, types: list[str]) -> dict:
    """``space_time.build_record`` with the disaster types as an argument (same logic otherwise)."""
    isos = list(geo["isos"])
    events = load_emdat_events(st.CACHE).filter(
        pl.col("ISO").is_in(isos)
        & pl.col("Disaster Type").is_in(types)
        & pl.col("date").dt.year().is_between(st.FIRST_YEAR, st.LAST_YEAR)
    )
    resolved = pl.from_pandas(load_resolved_units(isos, st.CACHE)).select(
        pl.col("DisNo."),
        pl.col("gid"),
        pl.col("name"),
        pl.col("admin_level").cast(pl.Int8),
        pl.col("geocoding_q").cast(pl.Int8),
        pl.col("overlap"),
    )
    geography = event_geography(events, resolved=resolved)
    meta = {
        row["DisNo."]: (row["ISO"], row["year"])
        for row in events.select("DisNo.", "ISO", pl.col("date").dt.year().alias("year")).iter_rows(named=True)
    }
    atoms = geo["atoms"]
    atoms_of_adm1 = {gid: np.flatnonzero(atoms["parent"].to_numpy() == gid) for gid in geo["adm1"]["gid"]}
    atoms_of_country = {iso: np.flatnonzero(atoms["iso"].to_numpy() == iso) for iso in isos}
    index = geo["unit_index"]

    keys: dict[tuple, int] = {}
    unions: dict[tuple, np.ndarray] = {}
    for (disno,), rows in geography.group_by("DisNo.", maintain_order=True):
        iso, year = meta[disno]
        named: dict[str, list[str]] = {}
        for admin, gid in rows.filter(pl.col("gid").is_not_null()).select("admin_level", "gid").iter_rows():
            if admin in st.LEVEL_OF_ADMIN and gid in index[st.LEVEL_OF_ADMIN[admin]].index:
                named.setdefault(st.LEVEL_OF_ADMIN[admin], []).append(gid)
        if "ADM1" in named:
            level, found = (
                "ADM1",
                np.unique(
                    np.concatenate(
                        [atoms_of_adm1[g] for g in named["ADM1"]]
                        + [index["ADM2"].loc[named.get("ADM2", [])].to_numpy()]
                    )
                ),
            )
        elif "ADM2" in named:
            level, found = "ADM2", np.unique(index["ADM2"].loc[named["ADM2"]].to_numpy())
        else:
            level, found = "ADM0", atoms_of_country[iso]
        key = (level, year, tuple(found.tolist()))
        keys[key] = keys.get(key, 0) + 1
        unions[key] = found
    ordered = list(keys)
    return {
        "keys": ordered,
        "multiplicity": np.array([keys[k] for k in ordered]),
        "unions": [unions[k] for k in ordered],
        "n_events": int(sum(keys.values())),
    }


def main(classes: list[str]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    isos = tuple(resolve_isos(load_place("sea")))
    started = time.time()
    geo = st.build_geography(isos)
    rx = st.rx5day_z(geo)
    atoms = geo["atoms"]
    pd.DataFrame(
        {
            "gid": atoms["gid"].to_numpy(),
            "iso": atoms["iso"].to_numpy(),
            "area_km2": atoms["area_km2"].to_numpy(),
            "river_z": geo["river_z"],
        }
    ).to_parquet(Path("data/processed/fine_flood/sea_atoms.parquet"))
    print(
        json.dumps({"countries": list(isos), "atoms": len(atoms), "setup_seconds": round(time.time() - started)}),
        flush=True,
    )

    rows, sizes = [], {}
    for name in classes:
        record = build_record(geo, CLASSES[name])
        sizes[name] = {"events": record["n_events"], "distinct_records": len(record["keys"])}
        print(name, json.dumps(sizes[name]), flush=True)
        model = st.build_model(geo, record, rx, river=True, rain=True, year_effect=True)
        began = time.time()
        with model:
            fit = pm.sample(**st.SAMPLE_KWARGS)
        free = az.summary(fit, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
        row = {
            "class": name,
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
        fit.to_netcdf(st.CACHE / "idata" / f"spatial_hazard_sea_{name}_M2.nc")
        pd.DataFrame(rows).to_csv(RESULTS / "c3_classes.csv", index=False)
        (RESULTS / "c3_classes_size.json").write_text(json.dumps(sizes, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or ["hydro", "flood"])
