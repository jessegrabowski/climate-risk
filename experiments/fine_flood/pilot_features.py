"""
Pilot step 1 (10 Dec 2026): small-stream features at the 10 km model cell, from the Copernicus-DEM terrain blocks (250 m lattice, ``upstream_km2`` and ``hand_m``).
Per country: log distance (m) from the cell centre to the nearest pixel with upstream area >= 10, 25, 100 km2, and the mean log1p(HAND) in the cell.
For MAR also the same distances from MERIT Hydro stream pixels (cached scratch lists ``merit_streams_upa<T>.npy``; licensed data, never committed).
Cells outside every terrain block (islands: Canaries, Madeira, Azores) get NaN and are counted. Metres per pixel use the block's mid-latitude (error a few % in the north-south long blocks).
Output: data/processed/fine_flood/pilot_features_<ISO>.npz
Usage: ``systemd-run --user --scope -p MemoryMax=7G -p MemorySwapMax=0 pixi run python -I experiments/fine_flood/pilot_features.py``
"""

import sys

from pathlib import Path

import numpy as np

from scipy.ndimage import distance_transform_edt, uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

from climate_risk import load_shapefile
from climate_risk.geo.raster import build_cell_grid, dissolve_place_boundary

OUT = Path("data/processed/fine_flood")
UNITS = {
    "MAR": ["mar"],
    "TUN": ["tun"],
    "EGY": ["egy"],
    "DZA": ["dza_w", "dza_e"],
    "SDN": ["sdn_n", "sdn_s"],
    "LBY": ["lby_w", "lby_e"],
    "ESP": ["esp_main"],
    "PRT": ["prt_main"],
}
THRESHOLDS = (10, 25, 100)
SCRATCH = Path("/home/jan/work/scratch/mar_runs")
R = 6_371_008.8


def sample_block(unit: str, lon: np.ndarray, lat: np.ndarray) -> dict[str, np.ndarray]:
    z = np.load(OUT / f"{unit}_terrain_250m.npz")
    ox, oy = (float(v) for v in z["origin"])
    up = np.nan_to_num(z["upstream_km2"], nan=0.0)
    h, w = up.shape
    row = np.floor((oy - lat) / c.STEP).astype(int)
    col = np.floor((lon - ox) / c.STEP).astype(int)
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    lat_mid = oy - h * c.STEP / 2
    sampling = (c.STEP * 110574.0, c.STEP * 111320.0 * np.cos(np.radians(lat_mid)))
    res = {}
    for t in THRESHOLDS:
        d = distance_transform_edt(up < t, sampling=sampling).astype("float32")
        v = np.full(len(lon), np.nan, dtype="float64")
        v[inside] = np.log(np.maximum(d[row[inside], col[inside]], 1.0))
        res[f"log_dist_s{t}"] = v
        del d
    hand = np.log1p(np.clip(np.nan_to_num(z["hand_m"], nan=np.nan), 0, None))
    m = np.isfinite(hand)
    s = uniform_filter(np.where(m, hand, 0.0), size=40, mode="nearest")
    n = uniform_filter(m.astype("float32"), size=40, mode="nearest")
    mh = np.where(n > 0.05, s / np.maximum(n, 1e-9), np.nan)
    v = np.full(len(lon), np.nan)
    v[inside] = mh[row[inside], col[inside]]
    res["mean_log_hand"] = v
    return res


def merit_dist(lon: np.ndarray, lat: np.ndarray, t: int) -> np.ndarray:
    pts = np.load(SCRATCH / f"merit_streams_upa{t}.npy")
    xyz = lambda lo, la: np.column_stack(
        [
            np.cos(np.radians(la)) * np.cos(np.radians(lo)),
            np.cos(np.radians(la)) * np.sin(np.radians(lo)),
            np.sin(np.radians(la)),
        ]
    )
    chord, _ = cKDTree(xyz(pts[:, 0], pts[:, 1])).query(xyz(lon, lat), workers=-1)
    return np.log(np.maximum(2 * R * np.arcsin(np.clip(chord / 2, 0, 1)), 1.0))


def main() -> None:
    world = load_shapefile("world", Path("data"))
    for iso, units in UNITS.items():
        boundary = dissolve_place_boundary(world[world["ISO_A3"] == iso], iso3=iso)
        grid = build_cell_grid(boundary, resolution_km=10.0)
        lon, lat = grid.cells["lon"].to_numpy(), grid.cells["lat"].to_numpy()
        feats: dict[str, np.ndarray] = {}
        for u in units:
            for k, v in sample_block(u, lon, lat).items():
                feats[k] = np.fmin(feats[k], v) if k in feats else v  # blocks are disjoint; fmin keeps the finite value
        if iso == "MAR":
            for t in THRESHOLDS:
                feats[f"merit_log_dist_s{t}"] = merit_dist(lon, lat, t)
        miss = int(np.isnan(feats["log_dist_s10"]).sum())
        np.savez(OUT / f"pilot_features_{iso.lower()}.npz", lon=lon, lat=lat, **feats)
        print(
            iso,
            "cells",
            len(lon),
            "cells outside the terrain blocks",
            miss,
            {k: round(float(np.nanmedian(v)), 2) for k, v in feats.items()},
            flush=True,
        )


if __name__ == "__main__":
    main()
