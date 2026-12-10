"""
District model with satellite flooding (task 8 Dec f): ``space_time.py`` M2 (river + rain + year effect) against the same model
with a satellite term, for the four countries with Global Flood Database footprints (Laos, Cambodia, Vietnam, Thailand).

Covariates per ADM2 atom, from ``experiments/fine_flood/link_table.py 2`` (footprints x GHS-POP): the mean share of the atom's
observed area flooded per satellite event (an event counts for an atom when at least MIN_COVER of it was observed), and the
mean population inside the flooded pixels per event, each shrunk toward the country mean with K0 pseudo-events, logged and
standardised over the atoms that have data; atoms with no covered event get 0 (the mean, no information) and are counted.

Models (same record terms, so PSIS-LOO compares them):
    M2       river + rain + year effect (as in ``space_time.py``)
    M4a      M2 + c1 x z(log flooded share)         hazard side
    M4b      M4a + c2 x z(log flooded population) in the naming probability   (detection side; run with ``all``)
Usage: ``pixi run python -I experiments/spatial_hazard/space_time_sat.py [all]``
Output: results/2026-12-08-fine-flood/c2_sat4.csv, c2_sat4_loo.csv, c2_sat4_size.json; data/idata/spatial_hazard_sat4_<model>.nc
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
import pytensor.tensor as pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import space_time as st

from climate_risk.models.aggregation import Aggregation

ISOS = ("LAO", "KHM", "VNM", "THA")
OUT = Path("results/2026-12-08-fine-flood")
TABLE = Path("data/processed/fine_flood/link_atom_events.parquet")
MIN_COVER, K0 = 0.2, 3.0
MODELS = {"M2": (False, False), "M4a": (True, False), "M4b": (True, True)}  # name: (hazard term, detection term)


def satellite_covariates(atoms: pd.DataFrame) -> dict:
    """Standardised log flooded share and log flooded population per atom, in the atoms' row order."""
    t = (
        pl.read_parquet(TABLE)
        .with_columns(
            (pl.col("observed_km2") / pl.col("region_area_km2")).alias("coverage"),
            (pl.col("flooded_km2") / pl.col("observed_km2")).alias("share"),
        )
        .filter(pl.col("coverage") >= MIN_COVER)
    )
    country = t.group_by("iso").agg(
        (pl.col("flooded_km2").sum() / pl.col("observed_km2").sum()).alias("c_share"),
        pl.col("flooded_pop").mean().alias("c_pop"),
    )
    per = (
        t.group_by("gid", "iso")
        .agg(pl.len().alias("n"), pl.col("share").sum().alias("s"), pl.col("flooded_pop").sum().alias("p"))
        .join(country, on="iso")
        .with_columns(
            ((pl.col("s") + K0 * pl.col("c_share")) / (pl.col("n") + K0)).alias("share_hat"),
            ((pl.col("p") + K0 * pl.col("c_pop")) / (pl.col("n") + K0)).alias("pop_hat"),
        )
    )
    frame = pl.DataFrame({"gid": atoms["gid"].to_numpy()}).join(per, on="gid", how="left")
    n = frame["n"].fill_null(0).to_numpy()
    out = {"n_events": n}
    for name, col, transform in (
        ("share_z", "share_hat", lambda v: np.log(v + 1e-6)),
        ("pop_z", "pop_hat", lambda v: np.log1p(v)),
    ):
        v = frame[col].to_numpy().astype(float)
        have = n > 0
        logv = np.where(have, transform(np.where(have, v, 1.0)), np.nan)
        mean, sd = np.nanmean(logv), np.nanstd(logv)
        out[name] = np.where(have, (logv - mean) / sd, 0.0)
    return out


def build_model(geo: dict, record: dict, rx: np.ndarray, sat: dict, *, hazard: bool, detection: bool) -> pm.Model:
    """``space_time.build_model`` (river, rain, year effect on) with the satellite terms added."""
    atoms = geo["atoms"]
    n_atoms, n_years, n_levels = len(atoms), len(st.YEARS), len(st.LEVELS)
    country_idx = pd.factorize(atoms["iso"], sort=True)[0]
    n_countries = country_idx.max() + 1
    area = atoms["area_km2"].to_numpy()
    n_all_units = sum(geo["n_units"].values())
    offsets = np.cumsum([0, *[geo["n_units"][lv] for lv in st.LEVELS[:-1]]])
    center_unit = np.stack([offsets[i] + geo["unit_of_atom"][lv] for i, lv in enumerate(st.LEVELS)])
    population_z = geo["population_z"]
    pop_sat = np.zeros(
        n_all_units
    )  # flooded-population z per unit: the atom's own at ADM2, the mean of its atoms above
    for i, lv in enumerate(st.LEVELS):
        cols = geo["unit_of_atom"][lv]
        sums = np.bincount(cols, weights=sat["pop_z"], minlength=geo["n_units"][lv])
        counts = np.bincount(cols, minlength=geo["n_units"][lv])
        pop_sat[offsets[i] : offsets[i] + geo["n_units"][lv]] = sums / np.maximum(counts, 1)

    rows, columns = [], []
    for k, (level, year, _) in enumerate(record["keys"]):
        union = record["unions"][k]
        rows.append(np.full(len(union), k))
        columns.append(st.LEVELS.index(level) * n_atoms * n_years + union * n_years + (year - st.FIRST_YEAR))
    union_operator = Aggregation(
        units=tuple(f"record {k}" for k in range(len(record["keys"]))),
        rows=np.concatenate(rows),
        columns=np.concatenate(columns),
        weights=np.ones(sum(len(r) for r in rows)),
        n_cells=n_levels * n_atoms * n_years,
    )
    coords = {
        "atom": np.arange(n_atoms),
        "year": st.YEARS,
        "unit": np.arange(n_all_units),
        "level": list(st.LEVELS),
        "record": union_operator.units,
        "country": np.arange(n_countries),
    }
    with pm.Model(coords=coords) as model:
        total_area = float(area.sum())
        intercept = pm.Normal(
            "intercept", mu=np.log(st.PRIOR_EVENT_CENTERS_PER_COUNTRY * n_countries / (total_area * n_years)), sigma=1.0
        )
        eta = intercept + pt.zeros((n_atoms, n_years))
        country_sd = pm.HalfNormal("country_offset_sd", sigma=0.5)
        country_standard = pm.Normal("country_offset_standard", mu=0.0, sigma=1.0, dims="country")
        eta = eta + (country_sd * country_standard)[country_idx][:, None]
        river_slope = pm.Normal("river_slope", mu=0.0, sigma=1.0)
        eta = eta + river_slope * geo["river_z"][:, None]
        rx_slope = pm.Normal("rx5day_slope", mu=0.0, sigma=1.0)
        eta = eta + rx_slope * rx
        if hazard:
            sat_slope = pm.Normal("sat_share_slope", mu=0.0, sigma=1.0)
            eta = eta + sat_slope * sat["share_z"][:, None]
        year_sd = pm.HalfNormal("year_effect_sd", sigma=0.3)
        step = pm.Normal("year_effect_step", mu=0.0, sigma=1.0, shape=n_years - 1)
        walk = pm.Deterministic("year_effect", pt.concatenate([pt.zeros(1), pt.cumsum(year_sd * step)]), dims="year")
        eta = eta + walk[None, :]
        intensity = area[:, None] * pt.exp(eta)
        naming_intercept = pm.Normal("naming_intercept", mu=0.0, sigma=1.5)
        naming_slope = pm.Normal("naming_slope", mu=0.0, sigma=1.0)
        linear = naming_intercept + naming_slope * population_z
        if detection:
            sat_detect = pm.Normal("sat_pop_slope", mu=0.0, sigma=1.0)
            linear = linear + sat_detect * pop_sat
        naming = pm.Deterministic("naming_probability", pm.math.invlogit(linear), dims="unit")
        level_probability = pm.Dirichlet("level_probability", a=np.ones(n_levels), dims="level")
        recorded = level_probability[:, None, None] * intensity[None, :, :] * naming[center_unit][:, :, None]
        recorded_rate = pm.Deterministic("recorded_rate", recorded.sum())
        pm.Poisson("event_count", mu=recorded_rate, observed=record["n_events"])
        pm.CustomDist(
            "record_count",
            union_operator.aggregate_symbolic(recorded.ravel()) / recorded_rate,
            logp=st.counted_logp,
            observed=record["multiplicity"],
            dims="record",
        )
    return model


def main(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    geo = st.build_geography(ISOS)
    rx = st.rx5day_z(geo)
    record = st.build_record(geo)
    sat = satellite_covariates(geo["atoms"])
    size = {
        "countries": len(ISOS),
        "atoms": len(geo["atoms"]),
        "events": record["n_events"],
        "distinct_records": len(record["keys"]),
        "atoms_with_satellite_data": int((sat["n_events"] > 0).sum()),
        "atoms_without": int((sat["n_events"] == 0).sum()),
        "corr_share_z_river_z": float(np.corrcoef(sat["share_z"], geo["river_z"])[0, 1]),
        "corr_share_z_population_z_adm2": float(
            np.corrcoef(sat["share_z"], geo["population_z"][: len(geo["atoms"])])[0, 1]
        ),
        "setup_seconds": round(time.time() - started),
    }
    print(json.dumps(size), flush=True)
    (OUT / "c2_sat4_size.json").write_text(json.dumps(size, indent=2))
    rows, loos = [], {}
    for name in names:
        hazard, detection = MODELS[name]
        model = build_model(geo, record, rx, sat, hazard=hazard, detection=detection)
        began = time.time()
        with model:
            fit = pm.sample(**st.SAMPLE_KWARGS)
            pm.compute_log_likelihood(fit, var_names=["record_count"], progressbar=False)
        free = az.summary(fit, var_names=[v.name for v in model.free_RVs], kind="diagnostics")
        loos[name] = az.loo(fit, var_name="record_count")
        row = {
            "model": name,
            "seconds": round(time.time() - began),
            "divergences": int(fit.sample_stats["diverging"].sum()),
            "max_r_hat": float(free["r_hat"].max()),
            "min_ess_bulk": float(free["ess_bulk"].min()),
        }
        for term in ("river_slope", "rx5day_slope", "sat_share_slope", "sat_pop_slope", "naming_slope"):
            if term in fit.posterior:
                draws = fit.posterior[term].to_numpy().ravel()
                lo, hi = az.hdi(draws, prob=0.89)
                row |= {
                    f"{term}_mean": float(draws.mean()),
                    f"{term}_hdi89_lb": float(lo),
                    f"{term}_hdi89_ub": float(hi),
                }
        rows.append(row)
        print(json.dumps(row), flush=True)
        fit.to_netcdf(st.CACHE / "idata" / f"spatial_hazard_sat4_{name}.nc")
        pd.DataFrame(rows).to_csv(OUT / "c2_sat4.csv", index=False)
    if len(loos) > 1:
        table = az.compare(loos, round_to=2)
        table.to_csv(OUT / "c2_sat4_loo.csv")
        print(table[["rank", "elpd", "se", "elpd_diff", "dse", "p"]], flush=True)


if __name__ == "__main__":
    main(["M2", "M4a", "M4b"] if "all" in sys.argv[1:] else ["M2", "M4a"])
