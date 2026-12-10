"""
Build the automatic units (map_gate.split_units) for IDN, PHL, MYS from the existing 250 m terrain blocks (10 Dec 2026).
Writes results/2026-12-08-fine-flood/auto_units_<ISO>.csv (gid -> unit) and data/processed/fine_flood/<unit>_terrain_250m.npz
(a symlink to the parent block when a unit lies in one block; a mosaic of the Sulawesi and Papua blocks for IDN_U2). The lattice is common to all blocks.
Districts whose representative point lies outside the unit's grid get no pixels (reported by unit_index_exposure).
Usage: ``pixi run python -I experiments/fine_flood/auto_units_build.py``
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import map_gate as mg

from climate_risk.data.gadm import load_units_in_country

OUT = Path("data/processed/fine_flood")
PARENT = {"MYS": ["mys"], "PHL": ["phl"]}  # one block
IDN_PARENT = {0: "idn_jav", 1: "idn_sum", 3: "idn_kal"}


def main() -> None:
    sh = (
        pd.concat([pd.read_csv(c.RESULTS / "district_shares.csv"), pd.read_csv(c.RESULTS / "district_shares_nafr.csv")])
        .drop_duplicates("gid")
        .set_index("gid")
    )
    for iso in ["IDN", "PHL", "MYS"]:
        d = load_units_in_country(iso, c.district_level(iso), c.CACHE).reset_index(drop=True)
        ok = d.geometry.notna() & ~d.geometry.is_empty
        d = d[ok].reset_index(drop=True)
        pop = d["gid"].map(sh["pop2020"]).fillna(0).to_numpy()
        lab = mg.split_units(d, pop)
        pd.DataFrame(dict(gid=d["gid"], unit=[f"{iso}_U{k}" for k in lab])).to_csv(
            c.RESULTS / f"auto_units_{iso}.csv", index=False
        )
        for k in range(lab.max() + 1):
            name = f"{iso}_U{k}".lower()
            dst = OUT / f"{name}_terrain_250m.npz"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if iso == "IDN" and k == 2:
                mosaic(dst)
            else:
                src = IDN_PARENT[k] if iso == "IDN" else iso.lower()
                dst.symlink_to(f"{src}_terrain_250m.npz")
            print(name, "->", "mosaic" if (iso == "IDN" and k == 2) else dst.resolve().name, flush=True)


def mosaic(dst: Path) -> None:
    parts = [
        np.load(OUT / "idn_sul_terrain_250m.npz"),
        np.load(OUT / "idn_pap_terrain_250m.npz"),
    ]  # later parts win where finite
    ox = min(float(p["origin"][0]) for p in parts)
    oy = max(float(p["origin"][1]) for p in parts)
    east = max(float(p["origin"][0]) + p["hand_m"].shape[1] * c.STEP for p in parts)
    south = min(float(p["origin"][1]) - p["hand_m"].shape[0] * c.STEP for p in parts)
    shape = (int(round((oy - south) / c.STEP)), int(round((east - ox) / c.STEP)))
    out = {}
    for key in ["hand_m", "elevation_m", "slope_deg", "upstream_km2"]:
        a = np.full(shape, np.nan, dtype="float32")
        for p in parts:
            r0 = int(round((oy - float(p["origin"][1])) / c.STEP))
            c0 = int(round((float(p["origin"][0]) - ox) / c.STEP))
            v = p[key].astype("float32")
            sl = (slice(r0, r0 + v.shape[0]), slice(c0, c0 + v.shape[1]))
            a[sl] = np.where(np.isfinite(v), v, a[sl])
        out[key] = a
    np.savez_compressed(dst, origin=np.array([ox, oy]), step=c.STEP, stream_km2=parts[0]["stream_km2"], **out)
    print("mosaic shape", shape)


if __name__ == "__main__":
    main()
