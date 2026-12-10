"""
Sea-connected low-land share at water levels 1, 2 and 5 m on the 250 m Vietnam grid (9 Dec 2026), rebuilt from the per-tile 90 m labels of
``experiments/coastal_surge/lecz.py`` (``data/raw/coastal_surge/lecz_tmp/levels/<tile>.npz``: 8-connected labels of elevation <= level, and the
sea mask, which already requires elevation <= 0 inside the coastline). Pieces are stitched across tile edges with ``lecz.stitch`` (tiles of the
box 7-24 N, 100-111 E; a piece joined to the sea only through a tile outside the box would be missed). A 90 m pixel counts when it is land, its
piece is sea-connected; the 250 m value is that count over the land pixels it contains (0 where it has no land). Tiles missing from the label
directory (N11E105, N21E105; inland, no low land near the sea) count as 0.
Usage: ``pixi run python experiments/fine_flood/coastal_levels_250m.py``  Output: data/processed/fine_flood/vnm_coast_levels_250m.npz
"""

import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments/coastal_surge")
sys.path.insert(0, "experiments/fine_flood")
import common as c
import lecz

LEVELS = {1.0: "coast1", 2.0: "coast2", 5.0: "coast5"}
TILES = Path("data/raw/coastal_surge/lecz_tmp/levels")
OUT = Path("data/processed/fine_flood")


def main() -> None:
    z = np.load(OUT / "vnm_terrain_250m.npz")
    ox, oy = z["origin"]
    shape = z["hand_m"].shape
    keys = []
    for lat in range(7, 24):
        for lon in range(100, 111):
            if (TILES / f"{lecz.tile_name(lat, lon)}.npz").exists():
                keys.append((lat, lon))
    print(len(keys), "label tiles", flush=True)
    results = {}
    for lat, lon in keys:
        data = np.load(TILES / f"{lecz.tile_name(lat, lon)}.npz")
        sea = np.unpackbits(data["sea"])[: 1200 * 1200].reshape(1200, 1200).astype(bool)
        entry = {"key": (lat, lon), "shape": (1200, 1200)}
        for level in LEVELS:
            labels = data[f"l{lecz.nm(level)}"]
            seeds = np.unique(labels[(labels > 0) & sea])
            entry[level] = {
                "count": int(labels.max()),
                "seeds": seeds[seeds > 0],
                "north": labels[0].copy(),
                "south": labels[-1].copy(),
                "west": labels[:, 0].copy(),
                "east": labels[:, -1].copy(),
            }
        results[(lat, lon)] = entry
    offsets, flags = {}, {}
    for level in LEVELS:
        offsets[level], flags[level] = lecz.stitch(results, level)
    inside = {name: np.zeros(shape) for name in LEVELS.values()}
    land_count = np.zeros(shape)
    for lat, lon in keys:
        data = np.load(TILES / f"{lecz.tile_name(lat, lon)}.npz")
        sea = np.unpackbits(data["sea"])[: 1200 * 1200].reshape(1200, 1200).astype(bool)
        land = ~sea
        lat_px = lat + 1 - (np.arange(1200) + 0.5) / 1200
        lon_px = lon + (np.arange(1200) + 0.5) / 1200
        r = np.floor((oy - lat_px) / c.STEP).astype(int)
        col = np.floor((lon_px - ox) / c.STEP).astype(int)
        ok_r, ok_c = (r >= 0) & (r < shape[0]), (col >= 0) & (col < shape[1])
        if not ok_r.any() or not ok_c.any():
            continue
        rr, cc = np.where(ok_r)[0], np.where(ok_c)[0]
        flat = (r[rr][:, None] * shape[1] + col[cc][None, :]).ravel()
        sub_land = land[np.ix_(rr, cc)].ravel()
        land_count += np.bincount(flat, weights=sub_land, minlength=shape[0] * shape[1]).reshape(shape)
        for level, name in LEVELS.items():
            labels = data[f"l{lecz.nm(level)}"]
            wet = (labels > 0) & flags[level][offsets[level][(lat, lon)] + labels] & land
            inside[name] += np.bincount(
                flat, weights=wet[np.ix_(rr, cc)].ravel(), minlength=shape[0] * shape[1]
            ).reshape(shape)
    share = {
        name: np.where(land_count > 0, inside[name] / np.maximum(land_count, 1), 0.0).astype("float32")
        for name in LEVELS.values()
    }
    np.savez_compressed(OUT / "vnm_coast_levels_250m.npz", **share)
    for name, v in share.items():
        print(
            name,
            "share of 250 m pixels with any sea-connected land",
            round(float((v > 0).mean()), 3),
            "mean",
            round(float(v.mean()), 3),
        )


if __name__ == "__main__":
    main()
