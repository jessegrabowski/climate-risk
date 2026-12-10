"""
Sentinel-1 pixel table (task 8 Dec c): Global Flood Monitoring scenes counted onto the ~90 m (3 arcsecond) terrain grid.

For every acquisition day the 20 m rasters of all tiles and slices are read in row blocks and counted per 90 m cell:
``obs`` (20 m pixels in the satellite swath, not excluded by the product's exclusion mask, not permanent water in the
reference water mask), ``fl`` (of those, flooded) and ``ex`` (in the swath but excluded). A file without an exclusion layer
is skipped, because its pixels cannot be called observed. Counts from slices of one day are added.

Rows kept per day (cells inside Laos with finite HAND, ``obs`` at least MIN_OBS of the ~21 pixels in a cell):
``kind`` 1 = flooded (``fl`` > 0; all up to CAP_POSITIVE, then a random draw), 0 = observed and not flooded (a uniform draw of
NEGATIVES_PER_POSITIVE per flooded cell, up to CAP_NEGATIVE), 2 = excluded cells (``ex`` > ``obs``; a uniform draw of up to
CAP_EXCLUDED, only for the check of whether the exclusion mask follows terrain). Days with fewer than MIN_POSITIVE flooded
cells are dropped from the table but listed in the day summary. The draw rate differs between days, so models carry a day
intercept.

Static layers (HAND, elevation, slope, upstream area, distance to river, ADM2 district) are written once as .npy files under
``data/processed/fine_flood/t90/`` and attached to the rows. Needs ``hand.py`` to have written ``laos_terrain_90m.npz``.

Usage: ``pixi run python -I experiments/fine_flood/s1_pixel_table.py [YYYYMMDD ...]`` (days given: test run, no table written)
Output: data/processed/fine_flood/s1_pixel_table_90m.parquet (gitignored), results/2026-12-08-fine-flood/s1_day_summary.csv
"""

import re
import sys

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))

GFM = Path("data/raw/fine_flood/gfm")
OUT = Path("data/processed/fine_flood")
T90 = OUT / "t90"
SUMMARY = Path("results/2026-12-08-fine-flood/s1_day_summary.csv")
FLOOD = re.compile(r"AS_(E\d+N\d+T3)_ENSEMBLE_FLOOD_(\d{8})T(\d{6})_VV_AS020M_.*\.tif")
COARSE = 3 / 3600
X0, Y0 = 99.8, 22.7  # upper-left corner of the 90 m grid (LAOS_BOX padded by 0.2 degrees)
GH, GW = 10800, 9720
MIN_OBS, MIN_POSITIVE = 5, 100
CAP_POSITIVE, CAP_NEGATIVE, CAP_EXCLUDED, NEGATIVES_PER_POSITIVE = 150_000, 150_000, 50_000, 10
SEED = 20261208
CHUNK = 512  # 20 m rows read at a time


def build_static() -> None:
    """Write the 90 m terrain layers, the district raster and the distance to river as .npy files."""
    import common as c

    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from scipy.ndimage import distance_transform_edt

    from climate_risk.data_functions.rivers_data_loader import load_rivers_data

    T90.mkdir(parents=True, exist_ok=True)
    terrain = np.load(OUT / "laos_terrain_90m.npz")
    assert terrain["hand_m"].shape == (GH, GW), terrain["hand_m"].shape
    assert np.allclose(terrain["origin"], (X0, Y0)) and abs(float(terrain["step"]) - COARSE) < 1e-12
    for name, short in [("hand_m", "hand"), ("elevation_m", "dem"), ("slope_deg", "slope"), ("upstream_km2", "upa")]:
        np.save(T90 / f"{short}.npy", terrain[name].astype("float32"))
    transform = Affine(COARSE, 0, X0, 0, -COARSE, Y0)
    adm2 = c.laos_units(2)
    district = rasterize(
        [(g, i) for i, g in enumerate(adm2.geometry, 1)], out_shape=(GH, GW), transform=transform, fill=0, dtype="int16"
    )
    np.save(T90 / "district.npy", district)
    rivers = load_rivers_data(c.CACHE, include_medium=True).clip(c.LAOS_BOX)
    mask = rasterize(
        [(g, 1) for g in rivers.geometry],
        out_shape=(GH, GW),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    ).astype(bool)
    dy = COARSE * 111_320.0
    dx = dy * np.cos(np.radians(18.0))
    river = distance_transform_edt(~mask, sampling=(dy, dx)).astype("float32")
    np.save(T90 / "river_m.npy", river)
    adm2.assign(number=np.arange(1, len(adm2) + 1)).drop(columns="geometry").to_csv(T90 / "districts.csv", index=False)
    print("static layers written", flush=True)


def reference_path(tile: str, day: str, folder: Path) -> Path | None:
    found = sorted(p for p in folder.glob("*REFERENCE_WATER*.tif") if tile in p.name and p.name.endswith(f"_{day}.tif"))
    found.sort(key=lambda p: not p.name.startswith("AS_"))
    return found[0] if found else None


def count_file(flood_path: Path, ref_path: Path | None, valid_cell: np.ndarray) -> dict[str, np.ndarray] | None:
    """Counts of one flood raster per 90 m cell: flat cell index and obs, fl, ex."""
    excl_path = Path(str(flood_path).replace("_ENSEMBLE_FLOOD_", "_ENSEMBLE_EXCLAYER_"))
    if not excl_path.exists():
        return None
    with rasterio.open(flood_path) as f, rasterio.open(excl_path) as e:
        h, w = min(f.height, e.height), min(f.width, e.width)
        b = f.bounds
        resx, resy = (b.right - b.left) / f.width, (b.top - b.bottom) / f.height
        lon = b.left + (np.arange(w) + 0.5) * resx
        lat = b.top - (np.arange(h) + 0.5) * resy
        ccol = np.floor((lon - X0) / COARSE).astype("int64")
        crow = np.floor((Y0 - lat) / COARSE).astype("int64")
        cols = np.flatnonzero((ccol >= 0) & (ccol < GW))
        rows = np.flatnonzero((crow >= 0) & (crow < GH))
        if len(cols) == 0 or len(rows) == 0:
            return None
        ca, cb, ra, rb = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        c0, r0 = int(ccol[ca]), int(crow[ra])
        nc, nr = int(ccol[cb - 1]) - c0 + 1, int(crow[rb - 1]) - r0 + 1
        obs, fl, ex = (np.zeros(nr * nc, dtype="int32") for _ in range(3))
        ref = rasterio.open(ref_path) if ref_path else None
        try:
            if ref is not None:
                rb_ = ref.bounds
                rres_x, rres_y = (rb_.right - rb_.left) / ref.width, (rb_.top - rb_.bottom) / ref.height
                rcol = np.floor((lon[ca:cb] - rb_.left) / rres_x).astype("int64")
                col_in = (rcol >= 0) & (rcol < ref.width)
            for start in range(ra, rb, CHUNK):
                stop = min(start + CHUNK, rb)
                window = ((start, stop), (ca, cb))
                fv, ev = f.read(1, window=window), e.read(1, window=window)
                swath = fv != 255
                perm = np.zeros(fv.shape, dtype=bool)
                if ref is not None:
                    rrow = np.floor((rb_.top - lat[start:stop]) / rres_y).astype("int64")
                    row_in = (rrow >= 0) & (rrow < ref.height)
                    if row_in.any() and col_in.any():
                        r_lo, r_hi = rrow[row_in].min(), rrow[row_in].max() + 1
                        c_lo, c_hi = rcol[col_in].min(), rcol[col_in].max() + 1
                        block = ref.read(1, window=((int(r_lo), int(r_hi)), (int(c_lo), int(c_hi))))
                        picked = block[
                            np.ix_(np.clip(rrow - r_lo, 0, r_hi - r_lo - 1), np.clip(rcol - c_lo, 0, c_hi - c_lo - 1))
                        ]
                        perm = (picked == 1) & row_in[:, None] & col_in[None, :]
                free = swath & (ev == 0) & ~perm
                flat = (crow[start:stop] - r0)[:, None] * nc + (ccol[ca:cb] - c0)[None, :]
                size = nr * nc
                obs += np.bincount(flat[free], minlength=size).astype("int32")
                fl += np.bincount(flat[free & (fv == 1)], minlength=size).astype("int32")
                ex += np.bincount(flat[swath & (ev == 1)], minlength=size).astype("int32")
        finally:
            if ref is not None:
                ref.close()
    nz = np.flatnonzero((obs + ex) > 0)
    cell = (r0 + nz // nc) * GW + (c0 + nz % nc)
    keep = valid_cell[cell]
    return dict(cell=cell[keep], obs=obs[nz][keep], fl=fl[nz][keep], ex=ex[nz][keep])


def process_day(args: tuple[str, list[str]]) -> tuple[dict, dict[str, np.ndarray] | None]:
    day, paths = args
    valid_cell = np.load(T90 / "valid.npy", mmap_mode="r")
    parts, skipped, no_ref = [], 0, 0
    for p in map(Path, paths):
        tile = FLOOD.fullmatch(p.name).group(1)
        ref = reference_path(tile, day, p.parent)
        no_ref += ref is None
        out = count_file(p, ref, valid_cell)
        if out is None:
            skipped += 1
        else:
            parts.append(out)
    summary = dict(day=day, files=len(paths), skipped_no_exclusion=skipped, no_reference=no_ref)
    if not parts:
        return summary | dict(cells=0, observed=0, flooded=0, excluded=0, kept=False), None
    cell = np.concatenate([x["cell"] for x in parts])
    order = np.argsort(cell, kind="stable")
    cell = cell[order]
    first = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
    cells = cell[first]
    counts = {
        k: np.add.reduceat(np.concatenate([x[k] for x in parts])[order].astype("int64"), first).astype("int32")
        for k in ("obs", "fl", "ex")
    }
    observed = counts["obs"] >= MIN_OBS
    flooded = observed & (counts["fl"] > 0)
    clean = observed & (counts["fl"] == 0)
    excluded = counts["ex"] > counts["obs"]
    summary |= dict(
        cells=len(cells),
        observed=int(observed.sum()),
        flooded=int(flooded.sum()),
        excluded=int(excluded.sum()),
        flooded_px20=int(counts["fl"].sum()),
    )
    if flooded.sum() < MIN_POSITIVE:
        return summary | dict(kept=False), None
    rng = np.random.default_rng([SEED, int(day)])
    pos = np.flatnonzero(flooded)
    if len(pos) > CAP_POSITIVE:
        pos = np.sort(rng.choice(pos, CAP_POSITIVE, replace=False))
    neg_pool = np.flatnonzero(clean)
    neg = np.sort(
        rng.choice(neg_pool, min(len(neg_pool), CAP_NEGATIVE, NEGATIVES_PER_POSITIVE * len(pos)), replace=False)
    )
    exc_pool = np.flatnonzero(excluded)
    exc = np.sort(rng.choice(exc_pool, min(len(exc_pool), CAP_EXCLUDED), replace=False))
    pick = np.concatenate([pos, neg, exc])
    kind = np.concatenate([np.ones(len(pos)), np.zeros(len(neg)), np.full(len(exc), 2)]).astype("int8")
    rows = dict(
        day=np.full(len(pick), int(day), dtype="int32"),
        cell=cells[pick],
        kind=kind,
        **{k: v[pick] for k, v in counts.items()},
    )
    return summary | dict(kept=True, positives=len(pos), negatives=len(neg), excluded_drawn=len(exc)), rows


def main() -> None:
    required = ("hand", "dem", "slope", "upa", "district", "river_m")
    if not all((T90 / f"{n}.npy").exists() for n in required):
        build_static()
    hand, district = np.load(T90 / "hand.npy", mmap_mode="r"), np.load(T90 / "district.npy", mmap_mode="r")
    np.save(T90 / "valid.npy", ((np.asarray(district) > 0) & np.isfinite(np.asarray(hand))).reshape(-1))
    valid_count = int(np.load(T90 / "valid.npy").sum())
    print("valid 90 m cells inside Laos:", valid_count, flush=True)

    by_day = defaultdict(list)
    for p in sorted(GFM.glob("order*/*/AS_*_ENSEMBLE_FLOOD_*.tif")):
        by_day[FLOOD.fullmatch(p.name).group(2)].append(str(p))
    days = sorted(by_day)
    test = sys.argv[1:]
    if test:
        days = [d for d in days if d in test]
    jobs = [(d, by_day[d]) for d in days]
    print(len(jobs), "days", flush=True)
    summaries, tables = [], []
    with ProcessPoolExecutor(6) as pool:
        for i, (s, rows) in enumerate(pool.map(process_day, jobs)):
            summaries.append(s)
            if rows is not None:
                tables.append(pl.DataFrame(rows))
            print(i, s, flush=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(summaries, infer_schema_length=None).write_csv(
        SUMMARY if not test else SUMMARY.with_name("s1_day_summary_test.csv")
    )
    if test:
        return
    table = pl.concat(tables)
    cell = table["cell"].to_numpy()
    layers = {n: np.load(T90 / f"{n}.npy", mmap_mode="r").reshape(-1) for n in required}
    table = table.with_columns(*[pl.Series(n, np.asarray(layers[n][cell])) for n in required])
    table.write_parquet(OUT / "s1_pixel_table_90m.parquet")
    print("table", table.shape, table.group_by("kind").len().sort("kind").to_dicts(), flush=True)


if __name__ == "__main__":
    main()
