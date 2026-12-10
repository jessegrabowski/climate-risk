"""
District stage keys and test (a) (task 9 Dec b, part 1).

Keys over ADM2 districts of the nine South-East Asia countries (same atoms and order as the district model):
    K0   population (GHS-POP, 2005 epoch for the test, 2020 for the tables)
    K1   population x exp(river slope x river z)   = population x the district model's flood intensity per km2 within a
         country (country offsets drop out of within-country shares). Three versions: flood-only pooled fit, hydro pooled
         fit, flood-only fit by group (mainland, maritime). IN SAMPLE: these fits used the tested events.
    K2   population x satellite flooded share per event (shrunk, K = 3 pseudo-events, only events with at least 20% of the
         district observed), only for districts the footprints reach (Laos, Cambodia, Vietnam, Thailand).

Test (a), rule fixed in advance: EM-DAT floods 2000-2018 that name districts or provinces. For an event naming the atom
set U in country c, a key's score is log(key mass in U / key mass in c) (log of the share of the key that falls on the
named units). Difference to K0 per event; a key replaces K0 only if the mean difference exceeds twice its standard error in
the countries where it is used. K2 is judged on the districts with footprints (key mass and K0 mass both taken over that
domain, events with at least one named district in it).

Usage: ``pixi run python experiments/fine_flood/district_keys.py``
Output: data/processed/fine_flood/sea_atoms_pop.parquet, data/processed/fine_flood/district_keys.parquet,
results/2026-12-08-fine-flood/test_a_keys.csv
"""

import sys

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import polars as pl
import rasterio

from exactextract import exact_extract
from exactextract.raster import RasterioRasterSource

sys.path.insert(0, "experiments/spatial_hazard")

import space_time as st
import space_time_class as stc

from climate_risk.config.registry import load_place, resolve_isos
from climate_risk.data.ghsl import population_raster

FOOT = Path("data/processed/fine_flood")
OUT = Path("results/2026-12-08-fine-flood/test_a_keys.csv")
FIRST, LAST = 2000, 2018
MIN_OBSERVED = 0.2
PSEUDO_EVENTS = 3.0
GROUPS = {"mainland5": ("MMR", "THA", "LAO", "KHM", "VNM"), "maritime4": ("IDN", "MYS", "PHL", "TLS")}


def population(atoms) -> pd.DataFrame:
    """GHS-POP sum per ADM2 atom for the 2005 and 2020 epochs."""
    out = {}
    for epoch in (2005, 2020):
        with rasterio.open(population_raster(epoch, st.CACHE)) as source:
            out[f"pop{epoch}"] = exact_extract(
                RasterioRasterSource(source), atoms[["geometry"]], ["sum"], output="pandas"
            )["sum"].to_numpy()
    return pd.DataFrame(out)


def slope(idata: str, term: str = "river_slope") -> float:
    """Posterior mean of a slope from a saved fit."""
    return float(az.from_netcdf(st.CACHE / "idata" / idata).posterior[term].mean())


def satellite_share(atoms: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Shrunk mean flooded share per event for each atom and the footprint domain mask."""
    table = pl.read_parquet(FOOT / "link_atom_events.parquet").filter(
        pl.col("observed_km2") >= MIN_OBSERVED * pl.col("region_area_km2")
    )
    table = table.with_columns((pl.col("flooded_km2") / pl.col("observed_km2")).alias("share"))
    per = table.group_by("gid").agg(pl.col("share").sum().alias("total"), pl.len().alias("n"))
    country = (
        table.group_by("iso").agg((pl.col("share").sum() / pl.len()).alias("country_mean")).to_pandas().set_index("iso")
    )["country_mean"]
    per = per.to_pandas().set_index("gid").reindex(atoms["gid"])
    n = per["n"].fillna(0).to_numpy()
    total = per["total"].fillna(0).to_numpy()
    prior = atoms["iso"].map(country).fillna(country.mean()).to_numpy()
    shrunk = (total + PSEUDO_EVENTS * prior) / (n + PSEUDO_EVENTS)
    return shrunk, n >= 1


def main() -> None:
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    atoms = geo["atoms"].reset_index(drop=True)
    saved = pd.read_parquet(FOOT / "sea_atoms.parquet")
    assert (saved["gid"].to_numpy() == atoms["gid"].to_numpy()).all(), "atom order differs from the district fits"
    pops = population(atoms)
    base = saved.join(pops)
    base["adm1"] = atoms["parent"].to_numpy()
    base.to_parquet(FOOT / "sea_atoms_pop.parquet")

    river_z = saved["river_z"].to_numpy()
    iso = saved["iso"].to_numpy()
    keys = {"K0": base["pop2005"].to_numpy().astype(float)}
    s_flood = slope("spatial_hazard_sea_flood_M2.nc")
    s_hydro = slope("spatial_hazard_sea_hydro_M2.nc")
    keys["K1_flood"] = keys["K0"] * np.exp(s_flood * river_z)
    keys["K1_hydro"] = keys["K0"] * np.exp(s_hydro * river_z)
    group_weight = keys["K0"].copy()
    for name, members in GROUPS.items():
        mask = np.isin(iso, members)
        z = (river_z[mask] - river_z[mask].mean()) / river_z[mask].std()
        group_weight[mask] = keys["K0"][mask] * np.exp(slope(f"spatial_hazard_rivertest_{name}.nc") * z)
    keys["K1_group"] = group_weight
    share, domain = satellite_share(base.assign(gid=saved["gid"]))
    keys["K2"] = np.where(domain, keys["K0"] * share, 0.0)
    print(
        {k: round(v, 3) for k, v in {"s_flood": s_flood, "s_hydro": s_hydro}.items()},
        "footprint districts",
        int(domain.sum()),
    )

    record = stc.build_record(geo, stc.CLASSES["flood"])
    rows = []
    for number, (level, year, union) in enumerate(record["keys"]):
        if level == "ADM0" or not FIRST <= year <= LAST:
            continue
        union = np.asarray(union)
        country = iso[union[0]]
        rows.append((country, year, union, int(record["multiplicity"][number])))
    print("events with named districts or provinces, 2000-2018:", sum(r[3] for r in rows), "records", len(rows))

    def log_share(weights: np.ndarray, union: np.ndarray, country: str, restrict: np.ndarray | None) -> float | None:
        in_country = iso == country
        if restrict is not None:
            union = union[restrict[union]]
            in_country = in_country & restrict
            if len(union) == 0:
                return None
        total = weights[in_country].sum()
        part = weights[union].sum()
        return float(np.log(part / total)) if part > 0 and total > 0 else None

    result = []
    for name in ("K1_flood", "K1_hydro", "K1_group", "K2"):
        restrict = domain if name == "K2" else None
        for scope in ("ALL", *isos):
            diffs = []
            for country, _, union, count in rows:
                if scope != "ALL" and country != scope:
                    continue
                if name == "K2" and country not in ("LAO", "KHM", "VNM", "THA"):
                    continue
                key_score = log_share(keys[name], union, country, restrict)
                base_score = log_share(keys["K0"], union, country, restrict)
                if key_score is None or base_score is None:
                    continue
                diffs += [key_score - base_score] * count
            diffs_array = np.array(diffs)
            if len(diffs_array) < 2:
                continue
            mean, se = diffs_array.mean(), diffs_array.std(ddof=1) / np.sqrt(len(diffs_array))
            result.append(
                {
                    "key": name,
                    "scope": scope,
                    "events": len(diffs_array),
                    "mean_log_score_diff": mean,
                    "se": se,
                    "ratio_to_se": mean / se if se > 0 else np.nan,
                    "beats_K0_by_2se": bool(mean > 2 * se),
                }
            )
    table = pd.DataFrame(result)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    pd.DataFrame({"gid": saved["gid"], "iso": iso, **keys, "sat_domain": domain, "sat_share": share}).to_parquet(
        FOOT / "district_keys.parquet"
    )


if __name__ == "__main__":
    main()
