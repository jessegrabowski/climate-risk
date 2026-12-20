"""Seasonal-water check of the SEA lowest HAND band (16 Dec 2026, coordinator approved; plan and predictions in cc-status first). Diagnostic only, no model change.

Per unit: (1) JRC Global Surface Water occurrence (v1.4_2021, tiles in data/raw/fine_flood/gsw, read with -I) as the maximum inside each 250 m pixel, as
experiments/fine_flood/gsw_occurrence.py does for North Africa; written to data/processed/joint_flood/gsw_occ_<unit>.npz (NOT to fine_flood: no abs2_tables_*_gsw file is
made, so the joint model's geometry cannot pick a mask up by accident). (2) The satellite footprints are re-read on the unit grid, as abs_prob_v2.build_tables does, on its
usable pixels (permanent and always-flooded water already removed), with and without the extra mask occurrence >= 5% (the North Africa threshold; >= 25% also reported).
HAND bins keep the unmasked edges (the model's bins). Lowest band = bins 0-1, as in hand_bins.py.
Usage (scheduler): pixi run python -u -I experiments/joint_flood/gsw_sea.py 27
"""

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path("experiments/fine_flood").resolve()))
import absolute_probability_country as apc
import common as c

FF = Path("data/processed/fine_flood")
GSW = Path("data/raw/fine_flood/gsw")
OUTD = Path("data/processed/joint_flood")
RES = Path("results/2026-12-13-joint-flood/real/gsw_sea.json")
UNITS = ["tha", "vnm", "mmr", "khm", "lao", "phl_u0", "phl_u1", "mys_u0", "mys_u1", "idn_u0", "idn_u1", "idn_u2", "idn_u3"]  # most flooded looks first
B, STRIP = 40, 400


def occurrence(stem, ox, oy, ny, nx, step):
    f = OUTD / f"gsw_occ_{stem}.npz"
    if f.exists():
        return np.load(f)["occ"]
    occ = np.zeros((ny, nx), dtype="uint8")
    tiles = sorted(GSW.glob("occurrence_*.tif"))
    for r0 in range(0, ny, STRIP):
        rows = min(STRIP, ny - r0)
        top = oy - r0 * step
        tf = rasterio.Affine(step, 0, ox, 0, -step, top)
        west, east, north, south = ox, ox + nx * step, top, top - rows * step
        part = np.zeros((rows, nx), dtype="uint8")
        for path in tiles:
            with rasterio.open(path) as src:
                b = src.bounds
                if b.right <= west or b.left >= east or b.top <= south or b.bottom >= north:
                    continue
                w = from_bounds(max(west, b.left), max(south, b.bottom), min(east, b.right), min(north, b.top), src.transform).round_offsets().round_lengths()
                if w.height < 1 or w.width < 1:  # tile only touches the strip edge (16 Dec: 0-row window failed)
                    continue
                a = src.read(1, window=w)
                a = np.where(a == 255, 0, a).astype("uint8")
                tmp = np.zeros((rows, nx), dtype="uint8")
                reproject(a, tmp, src_transform=src.window_transform(w), src_crs=src.crs, dst_transform=tf, dst_crs=src.crs, resampling=Resampling.max)
                part = np.maximum(part, tmp)
        occ[r0 : r0 + rows] = part
    np.savez_compressed(f, occ=occ, origin=np.array([ox, oy]), step=step)
    return occ


def ratio(flo, obs):
    lo, hi = flo[:2].sum() / max(obs[:2].sum(), 1), flo[2:].sum() / max(obs[2:].sum(), 1)
    return round(float(lo / hi), 2) if hi > 0 else None


def unit(stem):
    idx = np.load(FF / f"pixel_index_{stem}.npz")
    ox, oy = (float(v) for v in idx["origin"])
    step = float(idx["step"])
    ny, nx = idx["district"].shape
    del idx
    occ = occurrence(stem, ox, oy, ny, nx, step)
    t = np.load(FF / f"abs2_tables_{stem}.npz")
    use = t["use"].astype(bool)  # usable, permanent and always-flooded water removed (as in the tables)
    del t
    hand = np.load(FF / ("laos_terrain_250m.npz" if stem == "lao" else f"{stem}_terrain_250m.npz"))["hand_m"]
    x = np.log1p(np.clip(np.where(use, hand, np.nan), 0, None)).astype("float32")
    del hand
    edges = np.quantile(x[use][::17], np.linspace(0, 1, B + 1))  # as abs_prob_v2.build_tables
    edges[0], edges[-1] = -1.0, 1e9
    bin_id = (np.searchsorted(edges, np.nan_to_num(x), side="right") - 1).clip(0, B - 1).astype("int8")
    del x
    masks = {"none": use, "occ5": use & (occ < 5), "occ25": use & (occ < 25)}
    low = bin_id <= 1
    out = dict(pixels={k: int(v.sum()) for k, v in masks.items()},
               lowest_band_pixels_removed_occ5=round(float(1 - (masks["occ5"] & low).sum() / max((use & low).sum(), 1)), 3),
               other_pixels_removed_occ5=round(float(1 - (masks["occ5"] & ~low).sum() / max((use & ~low).sum(), 1)), 3))
    obs = {k: np.zeros(B) for k in masks}
    flo = {k: np.zeros(B) for k in masks}
    events = 0
    for e in c.gfd_events():
        band = apc.read_event(e["paths"], ox, oy, (ny, nx))
        if band is None:
            continue
        fl = band["flooded"]
        seen = np.isfinite(fl) & (band["clear_views"] > 0)
        hit = seen & (fl > 0)
        del band, fl
        if (hit & use).sum() < apc.MIN_PIXELS:
            continue
        events += 1
        for k, m in masks.items():
            obs[k] += np.bincount(bin_id[seen & m], minlength=B)
            flo[k] += np.bincount(bin_id[hit & m], minlength=B)
    out["events"] = events
    out["ratio"] = {k: ratio(flo[k], obs[k]) for k in masks}
    out["lowest_band_flooded_looks_removed_occ5"] = round(float(1 - flo["occ5"][:2].sum() / max(flo["none"][:2].sum(), 1)), 3)
    out["other_flooded_looks_removed_occ5"] = round(float(1 - flo["occ5"][2:].sum() / max(flo["none"][2:].sum(), 1)), 3)
    out["lowest_band_share_flooded"] = {k: round(float(flo[k][:2].sum() / max(flo[k].sum(), 1)), 3) for k in masks}
    return out


res = json.loads(RES.read_text()) if RES.exists() else {}
for stem in UNITS:
    if stem in res:
        continue
    res[stem] = unit(stem)
    print(stem, json.dumps(res[stem]), flush=True)
    RES.write_text(json.dumps(res, indent=1))
Path("results/2026-12-13-joint-flood/sim/fit_check_27_sea.json").write_text(json.dumps(res, indent=1))  # the scheduler's done marker
