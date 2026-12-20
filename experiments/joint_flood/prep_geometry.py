"""Step 2 input: real district geometry, covariates and satellite VIEW counts (no flood records are read or written here).

Districts = GADM level-2 units of the place (same atoms and order as the earlier district models). For each: population 2005, density, distance to the country's
densest large district (a 'main city' proxy), terrain features (the six of the current layer), river distance, centroid, and the number of pixel-views
per terrain-height (HAND, height above nearest drainage) bin. Districts with no satellite table get zero views and the country-mean features.
The flooded counts sit in the same cached file; they are deliberately NOT copied. They enter through prep_records.py, run only after the Step 2 report.

Usage: pixi run python -I experiments/joint_flood/prep_geometry.py      Output: data/processed/joint_flood/geometry_sea.npz
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments/spatial_hazard")
import space_time as st

from climate_risk.config.registry import load_place, resolve_isos

OUT = Path("data/processed/joint_flood")
FEATS = ("mean_x", "sd_x", "mean_slope", "stream_share", "mean_log_upstream", "mean_log_elev")


def match_units(atoms: pd.DataFrame, lon: np.ndarray, lat: np.ndarray, z) -> np.ndarray:
    """Row of units.npz for each atom, -1 if none. ``local`` is 1 + the district's position in its country's GADM table; checked by centroid distance.

    A country split in several units (islands) can list a district twice; the row with more usable views is kept.
    """
    row = np.full(len(atoms), -1)
    views = z["obs"].sum(1)
    iso = atoms["iso"].to_numpy()
    far = 0
    for c in pd.unique(iso):
        here = np.flatnonzero(iso == c)
        for r in np.flatnonzero(z["country"] == c):
            j = int(z["local"][r]) - 1
            if j >= len(here):
                raise ValueError(f"{c}: district number {j + 1} beyond its {len(here)} GADM units")
            a = here[j]
            far += bool(np.hypot(lon[a] - z["lon"][r], lat[a] - z["lat"][r]) > 1.0)
            if row[a] < 0 or views[r] > views[row[a]]:
                row[a] = r
    print("districts matched:", int((row >= 0).sum()), "of", len(atoms), "| centroid more than 1 degree away:", far, flush=True)
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    isos = tuple(resolve_isos(load_place("sea")))
    geo = st.build_geography(isos)
    atoms = geo["atoms"]
    saved = pd.read_parquet("data/processed/fine_flood/sea_atoms_pop.parquet")
    assert (saved["gid"].to_numpy() == atoms["gid"].to_numpy()).all()
    pts = atoms.geometry.representative_point()
    lon, lat = pts.x.to_numpy(), pts.y.to_numpy()
    iso, pop, area = atoms["iso"].to_numpy(), saved["pop2005"].to_numpy(float), atoms["area_km2"].to_numpy(float)
    density = np.maximum(pop, 1) / np.maximum(area, 0.1)
    city_km = np.zeros(len(atoms))
    for c in isos:  # main city = the districts holding the top 10% of density-weighted population; distance to the densest one above the country's median population
        m = np.flatnonzero(iso == c)
        big = m[pop[m] >= np.median(pop[m])]
        hub = big[np.argmax(density[big])]
        dx = (lon[m] - lon[hub]) * np.cos(np.deg2rad(lat[hub]))
        city_km[m] = 111.2 * np.hypot(dx, lat[m] - lat[hub])
    z = np.load("data/processed/gp_part2/units.npz")
    row = match_units(atoms, lon, lat, z)
    ok = row >= 0
    feats = np.full((len(atoms), len(FEATS)), np.nan)
    feats[ok] = z["feats"][row[ok]]
    for c in isos:
        m = iso == c
        feats[m] = np.where(np.isfinite(feats[m]), feats[m], np.nan_to_num(np.nanmean(feats[m], 0)) if (m & ok).any() else 0.0)
    views = np.zeros((len(atoms), 40), "float32")
    views[ok] = z["obs"][row[ok]]
    n_obs = np.zeros(len(atoms))
    n_obs[ok] = z["n_obs"][row[ok]]
    unit = np.full(len(atoms), -1)
    unit[ok] = z["unit"][row[ok]]
    # one row per district and satellite event that saw at least 20% of it: how many pixel-views (views only, no flooded counts)
    sys.path.insert(0, "experiments/gp_part2")
    import prep_units as pu

    ev_d, ev_e, ev_n = [], [], []
    local = np.where(ok, z["local"][row], 0)
    for u, (_, stem) in enumerate(pu.UNITS.values()):
        here = np.flatnonzero(unit == u)
        if not len(here):
            continue
        t = np.load(pu.OUT / (f"abs2_tables_{stem}_gsw.npz" if (pu.OUT / f"abs2_tables_{stem}_gsw.npz").exists() else f"abs2_tables_{stem}.npz"))
        n_de = t["obs_e"].sum(2)[:, local[here]]
        e, j = np.nonzero(n_de >= np.maximum(0.2 * t["use_d"][local[here]], 1))
        ev_d.append(here[j]), ev_e.append(1000 * u + e), ev_n.append(n_de[e, j])
    ev_d, ev_e, ev_n = np.concatenate(ev_d), np.concatenate(ev_e), np.concatenate(ev_n)
    print("district-event looks:", len(ev_d), flush=True)
    np.savez_compressed(
        OUT / "geometry_sea.npz", ev_d=ev_d, ev_e=ev_e, ev_n=ev_n, gid=atoms["gid"].to_numpy(str), adm1=atoms["parent"].to_numpy(str), iso=iso.astype(str), lon=lon, lat=lat, pop=pop, area=area,
        density=density, city_km=city_km, river_z=geo["river_z"], feats=feats, views=views, n_obs=n_obs, unit=unit, row=row, Lb=z["Lb"], unit_names=z["unit_names"], unit_events=z["unit_events"],
    )
    d = pd.DataFrame(dict(iso=iso, seen=n_obs >= 1, n_obs=n_obs, pop=pop, city_km=city_km))
    print(d.groupby("iso").agg(districts=("seen", "size"), seen=("seen", "sum"), events=("n_obs", "mean"), city_km=("city_km", "median")).round(1))


if __name__ == "__main__":
    main()
